import java.awt.image.BufferedImage;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferByte;
import java.awt.image.DataBufferInt;
import java.awt.image.IndexColorModel;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Zero-copy, zero-allocation, VarHandle bus-optimized multi-channel Canny detector.
 * Operates strictly on 1D flat buffers and returns a zero-copy 1-bit binary BufferedImage.
 */
public class AdaptiveEdgeDetection {

    private static final float INV_SQRT3 = 0.57735026F;
    private static final float EPSILON = 1e-6F;
    private static final int[] PC_RADII = {1, 2, 4, 7};
    private static final int TILE_ROWS = 64;

    private static final VarHandle LONG_BE_VIEW =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.BIG_ENDIAN);
    private static final VarHandle INT_LE_VIEW =
            MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);

    private static final IndexColorModel BINARY_COLOR_MODEL = new IndexColorModel(
            1, 2,
            new byte[]{0, (byte) 255},
            new byte[]{0, (byte) 255},
            new byte[]{0, (byte) 255}
    );

    private int height;
    private int width;
    private int picsize;
    private int bitsetWords;

    private int threshold1 = 50;
    private int threshold2 = 230;
    private int threshold = 128;
    private int widGaussianKernel = 31;
    private float sigma = 1.0F;

    private boolean autoSigma = true;
    private boolean autoThreshold = true;
    private boolean autoHighPercentile = true;
    private boolean useOtsuThreshold = true;
    private boolean spatialAdaptation = true;
    private boolean colorEdges = true;
    private boolean speckleFilter = true;
    private boolean gapLinking = true;

    private boolean tJunctionSnapping = true;
    private boolean topologicalThinning = true;
    private boolean coarseMistySupport = true;
    private boolean ridgeDetection = false;
    private boolean angularHysteresis = true;
    private boolean phaseCongruencyFusion = true;
    private boolean surroundSuppression = true;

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
    private boolean lazySpatialActive;

    private int allocatedSize = 0;
    private int allocatedIntegralSize = 0;
    private int allocatedBitImageBytes = 0;
    private boolean ridgeBuffersAllocated = false;
    private boolean coarseBuffersAllocated = false;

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

    private final float[] gKernelBuf = new float[64];
    private final float[] d1KernelBuf = new float[64];
    private final float[] d2KernelBuf = new float[64];

    private final float[] coarseGKernelBuf = new float[64];
    private final float[] coarseD1KernelBuf = new float[64];
    private final float[] coarseD2DummyBuf = new float[64];
    private final float[] kernelGainOut = new float[1];

    private final int[] lapHistBuf = new int[2049];
    private final int[] gradHistBuf = new int[512];
    private final int[] otsuHist1024 = new int[1024];

    private int[] endXBuf;
    private int[] endYBuf;
    private int[] backXBuf;
    private int[] backYBuf;
    private int[] endDirXBuf;
    private int[] endDirYBuf;
    private int[] bridgePixelsBuf;

    /**
     * Executes the zero-copy Canny pipeline on a BufferedImage and returns a zero-copy 1-bit binary BufferedImage.
     */
    public BufferedImage applyCanny(BufferedImage sourceBitmap) {
        if (sourceBitmap == null || sourceBitmap.getWidth() == 0 || sourceBitmap.getHeight() == 0) {
            return new BufferedImage(1, 1, BufferedImage.TYPE_BYTE_BINARY);
        }
        try {
            processBitmap(sourceBitmap);
            return packToZeroCopyBitImage();
        } catch (Exception ex) {
            ex.printStackTrace();
            return new BufferedImage(sourceBitmap.getWidth(), sourceBitmap.getHeight(), BufferedImage.TYPE_BYTE_BINARY);
        }
    }

    /**
     * Runs the complete 1D pipeline directly over the source bitmap's underlying data buffer.
     */
    private void processBitmap(BufferedImage sourceBitmap) throws Exception {
        if (widGaussianKernel < 3 || widGaussianKernel > 60) {
            throw new Exception("The value of the widGaussianKernel is out of its valid range.");
        }
        if (!autoSigma && (sigma < 0.1F || sigma > 10.0F)) {
            throw new Exception("The value of sigma is out of its valid range (0.1 - 10.0).");
        }

        width = sourceBitmap.getWidth();
        height = sourceBitmap.getHeight();
        picsize = width * height;
        bitsetWords = (picsize + 63) >>> 6;

        ensureCapacity(width, height);
        Arrays.fill(flatMapBuf, 0, picsize, (byte) 0);
        Arrays.fill(edgeBitsetBuf, 0, bitsetWords, 0L);

        // Single-pass zero-copy ingestion: extracts luminance, luminance integral, and branchless color flag
        IngestResult ingest = ingestBufferedImage(sourceBitmap);

        inferImageStatistics(lumBuf);

        float effectiveSigma = autoSigma ? lastEffectiveSigma : sigma;
        float effectivePercentile = autoHighPercentile ? lastEffectiveHighPercentile : highPercentile;

        computeStepAndRidgeResponse(ingest.pixels, ingest.isColor, effectiveSigma, widGaussianKernel);

        float gradNoiseStd = Math.max(0.5F, lastNoiseStd) * lastFilterNoiseGain;
        float rawNoiseFloor = Math.max(3.4F, 3.3F * gradNoiseStd);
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
                    : Math.max(6, Math.round(effectiveSigma * 5.2F));
        }

        if (spatialAdaptation && autoThreshold && width >= 16 && height >= 16) {
            lazySpatialActive = true;
            runOccupancyGatedAdaptivePipeline(effectiveSigma, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        } else {
            lazySpatialActive = false;
            runGlobalPipeline(gradNoiseStd, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        }
    }

    private static final class IngestResult {
        final int[] pixels;
        final boolean isColor;

        IngestResult(int[] pixels, boolean isColor) {
            this.pixels = pixels;
            this.isColor = isColor;
        }
    }

    /**
     * Zero-copy ingestion from BufferedImage DataBuffer.
     * Fuses pixel access, branchless color detection, luminance extraction, and 64-bit integral image build.
     */
    private IngestResult ingestBufferedImage(BufferedImage image) {
        final int w = this.width;
        final int h = this.height;
        final int stride = w + 1;
        final int[] lum = this.lumBuf;
        final long[] lumInt = this.lumIntegralBuf;
        Arrays.fill(lumInt, 0, stride, 0L);

        DataBuffer db = image.getRaster().getDataBuffer();
        int imgType = image.getType();

        // Fast Path 1: Zero-copy direct int[] access (TYPE_INT_RGB / TYPE_INT_ARGB / TYPE_INT_BGR)
        if (db instanceof DataBufferInt && (imgType == BufferedImage.TYPE_INT_RGB
                || imgType == BufferedImage.TYPE_INT_ARGB
                || imgType == BufferedImage.TYPE_INT_ARGB_PRE)) {
            final int[] directPixels = ((DataBufferInt) db).getData();
            int colorMask = 0;

            for (int y = 0; y < h; y++) {
                long rowSum = 0L;
                int srcOff = y * w;
                int dstOff = (y + 1) * stride;
                int prevOff = y * stride;
                lumInt[dstOff] = 0L;

                for (int x = 0; x < w; x++) {
                    int p = directPixels[srcOff + x];
                    int r = (p >>> 16) & 0xFF;
                    int g = (p >>> 8) & 0xFF;
                    int b = p & 0xFF;
                    colorMask |= (r ^ g) | (g ^ b);
                    int l = (r * 77 + g * 150 + b * 29) >>> 8;
                    lum[srcOff + x] = l;
                    rowSum += l;
                    lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
                }
            }
            return new IngestResult(directPixels, colorMask != 0);
        }

        // Fast Path 2: Zero-copy direct byte[] access for grayscale
        if (db instanceof DataBufferByte && imgType == BufferedImage.TYPE_BYTE_GRAY) {
            final byte[] rawBytes = ((DataBufferByte) db).getData();
            for (int y = 0; y < h; y++) {
                long rowSum = 0L;
                int srcOff = y * w;
                int dstOff = (y + 1) * stride;
                int prevOff = y * stride;
                lumInt[dstOff] = 0L;

                for (int x = 0; x < w; x++) {
                    int l = rawBytes[srcOff + x] & 0xFF;
                    lum[srcOff + x] = l;
                    rowSum += l;
                    lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
                }
            }
            return new IngestResult(null, false);
        }

        // Fast Path 3: VarHandle 32-bit bus read for TYPE_4BYTE_ABGR
        if (db instanceof DataBufferByte && imgType == BufferedImage.TYPE_4BYTE_ABGR) {
            final byte[] rawBytes = ((DataBufferByte) db).getData();
            final int[] packedPixels = this.fallbackPixelBuf;
            int colorMask = 0;

            for (int y = 0; y < h; y++) {
                long rowSum = 0L;
                int srcOff = y * w;
                int dstOff = (y + 1) * stride;
                int prevOff = y * stride;
                lumInt[dstOff] = 0L;

                for (int x = 0; x < w; x++) {
                    int idx = srcOff + x;
                    // ABGR bytes in memory -> little-endian int: [R << 24 | G << 16 | B << 8 | A]
                    int word = (int) INT_LE_VIEW.get(rawBytes, idx << 2);
                    int r = (word >>> 24) & 0xFF;
                    int g = (word >>> 16) & 0xFF;
                    int b = (word >>> 8) & 0xFF;
                    colorMask |= (r ^ g) | (g ^ b);
                    packedPixels[idx] = (r << 16) | (g << 8) | b;
                    int l = (r * 77 + g * 150 + b * 29) >>> 8;
                    lum[idx] = l;
                    rowSum += l;
                    lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
                }
            }
            return new IngestResult(packedPixels, colorMask != 0);
        }

        // Fast Path 4: Direct byte[] read for TYPE_3BYTE_BGR (common ImageIO JPEG format)
        if (db instanceof DataBufferByte && imgType == BufferedImage.TYPE_3BYTE_BGR) {
            final byte[] rawBytes = ((DataBufferByte) db).getData();
            final int[] packedPixels = this.fallbackPixelBuf;
            int colorMask = 0;

            for (int y = 0; y < h; y++) {
                long rowSum = 0L;
                int srcOff = y * w;
                int dstOff = (y + 1) * stride;
                int prevOff = y * stride;
                int byteIdx = srcOff * 3;
                lumInt[dstOff] = 0L;

                for (int x = 0; x < w; x++) {
                    int b = rawBytes[byteIdx] & 0xFF;
                    int g = rawBytes[byteIdx + 1] & 0xFF;
                    int r = rawBytes[byteIdx + 2] & 0xFF;
                    byteIdx += 3;
                    colorMask |= (r ^ g) | (g ^ b);
                    packedPixels[srcOff + x] = (r << 16) | (g << 8) | b;
                    int l = (r * 77 + g * 150 + b * 29) >>> 8;
                    lum[srcOff + x] = l;
                    rowSum += l;
                    lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
                }
            }
            return new IngestResult(packedPixels, colorMask != 0);
        }

        // Fallback for custom ColorModels
        final int[] pixels = this.fallbackPixelBuf;
        image.getRGB(0, 0, w, h, pixels, 0, w);
        int colorMask = 0;
        for (int y = 0; y < h; y++) {
            long rowSum = 0L;
            int srcOff = y * w;
            int dstOff = (y + 1) * stride;
            int prevOff = y * stride;
            lumInt[dstOff] = 0L;

            for (int x = 0; x < w; x++) {
                int p = pixels[srcOff + x];
                int r = (p >>> 16) & 0xFF;
                int g = (p >>> 8) & 0xFF;
                int b = p & 0xFF;
                colorMask |= (r ^ g) | (g ^ b);
                int l = (r * 77 + g * 150 + b * 29) >>> 8;
                lum[srcOff + x] = l;
                rowSum += l;
                lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
            }
        }
        return new IngestResult(pixels, colorMask != 0);
    }

    /**
     * Packs the 1D flat edge map into a 1-bit binary BufferedImage using 64-bit VarHandle bus writes
     * and wraps the backing byte[] directly with zero copy.
     */
    private BufferedImage packToZeroCopyBitImage() {
        final int w = this.width;
        final int h = this.height;
        final int rowBytes = (w + 7) >>> 3;
        final int totalBytes = h * rowBytes;
        final byte[] outBytes = this.bitImageBuf;
        final byte[] flatMap = this.flatMapBuf;

        Arrays.fill(outBytes, 0, totalBytes, (byte) 0);

        final int fullLongsPerRow = w >>> 6;
        final int tailStartX = fullLongsPerRow << 6;

        for (int y = 0; y < h; y++) {
            int srcRowOff = y * w;
            int dstRowByteOff = y * rowBytes;

            // 64-bit bus-aligned word packing (8 bytes = 64 pixels per VarHandle.set)
            for (int lw = 0; lw < fullLongsPerRow; lw++) {
                int baseX = srcRowOff + (lw << 6);
                long packed = 0L;
                for (int b = 0; b < 64; b++) {
                    packed = (packed << 1) | (flatMap[baseX + b] & 1L);
                }
                LONG_BE_VIEW.set(outBytes, dstRowByteOff + (lw << 3), packed);
            }

            // Remaining tail pixels (< 64)
            int x = tailStartX;
            int byteCursor = dstRowByteOff + (fullLongsPerRow << 3);
            while (x < w) {
                int bVal = 0;
                int limit = Math.min(8, w - x);
                for (int bit = 0; bit < limit; bit++) {
                    bVal |= (flatMap[srcRowOff + x + bit] & 1) << (7 - bit);
                }
                outBytes[byteCursor++] = (byte) bVal;
                x += 8;
            }
        }

        DataBufferByte dataBuffer = new DataBufferByte(outBytes, totalBytes);
        WritableRaster raster = Raster.createPackedRaster(dataBuffer, w, h, 1, null);
        return new BufferedImage(BINARY_COLOR_MODEL, raster, false, null);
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

        final int stride = width + 1;
        final int lx0 = Math.max(0, x - lazyLocalR);
        final int lx1 = Math.min(width, x + lazyLocalR + 1);
        final int ly0 = Math.max(0, y - lazyLocalR);
        final int ly1 = Math.min(height, y + lazyLocalR + 1);
        final int cx0 = Math.max(0, x - lazyCoreR);
        final int cx1 = Math.min(width, x + lazyCoreR + 1);
        final int cy0 = Math.max(0, y - lazyCoreR);
        final int cy1 = Math.min(height, y + lazyCoreR + 1);

        int ringArea = Math.max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
        float invRingArea = 1.2533F / ringArea;

        float unclippedL1 = (rectSumFloat(energyIntegralA, stride, lx0, ly0, lx1, ly1)
                - rectSumFloat(energyIntegralA, stride, cx0, cy0, cx1, cy1)) * invRingArea;
        float clippedL1 = (rectSumFloat(energyIntegralClipped, stride, lx0, ly0, lx1, ly1)
                - rectSumFloat(energyIntegralClipped, stride, cx0, cy0, cx1, cy1)) * invRingArea;

        int ox0 = Math.max(0, x - lazyOccR);
        int ox1 = Math.min(width, x + lazyOccR + 1);
        int oy0 = Math.max(0, y - lazyOccR);
        int oy1 = Math.min(height, y + lazyOccR + 1);
        int occArea = Math.max(1, (ox1 - ox0) * (oy1 - oy0));
        float occupancy = (float) rectSumInt(activeCountIntegral, stride, ox0, oy0, ox1, oy1) / occArea;

        float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
        float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
        float denom = (float) Math.sqrt(blendedL1 * blendedL1 + lazyNoiseFloorSq);
        return rVal / denom;
    }

    private void fuseCoarseMistySpines(float baseSigma, float rawNoiseFloor) {
        final int w = this.width;
        final int h = this.height;
        final int size = this.picsize;
        float coarseSigma = Math.min(4.0F, Math.max(2.1F, baseSigma * 2.45F));
        int maxKw = Math.min(widGaussianKernel, coarseGKernelBuf.length);
        int ckWidth = buildDerivativeKernels(coarseSigma, maxKw,
                coarseGKernelBuf, coarseD1KernelBuf, coarseD2DummyBuf, kernelGainOut);
        float coarseNoiseStd = Math.max(0.5F, lastNoiseStd) * kernelGainOut[0];
        float coarseFloor = Math.max(1.85F, 3.2F * coarseNoiseStd);

        convolveVerticalIntToFloat(lumBuf, workBufA, coarseGKernelBuf, ckWidth);
        convolveHorizontalIntToFloat(lumBuf, workBufB, coarseGKernelBuf, ckWidth);
        convolveHorizontalDiffFloat(workBufA, coarseDirXBuf, coarseD1KernelBuf, ckWidth);
        convolveVerticalDiffFloat(workBufB, coarseDirYBuf, coarseD1KernelBuf, ckWidth);

        final float[] coarseRaw = this.workBufA;
        final float[] coarseSubPix = this.workBufB;
        final float[] cDirX = this.coarseDirXBuf;
        final float[] cDirY = this.coarseDirYBuf;
        final float[] cNmsArr = this.coarseNmsBuf;

        for (int i = 0; i < size; i++) {
            float gx = cDirX[i];
            float gy = cDirY[i];
            float magSq = gx * gx + gy * gy;
            if (magSq <= EPSILON) {
                coarseRaw[i] = 0.0F;
                cDirX[i] = 0.0F;
                cDirY[i] = 0.0F;
            } else {
                float mag = (float) Math.sqrt(magSq);
                float inv = 1.0F / mag;
                coarseRaw[i] = mag;
                cDirX[i] = gx * inv;
                cDirY[i] = gy * inv;
            }
        }

        nonMaxSuppressionDevernay(cDirX, cDirY, coarseRaw, cNmsArr, coarseSubPix, coarseFloor * 0.55F);

        final float[] nmsMag = this.nmsMagBuf;
        final float[] rawMag = this.rawMagBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final float[] subPix = this.subPixOffsetBuf;
        final float[] intA = this.energyIntegralA;
        final float[] intClip = this.energyIntegralClipped;

        final int stride = w + 1;
        final int checkR = 6;
        final int margin = 6;
        final float minCoarsePeak = coarseFloor * 1.75F;
        final float fineExclusionGate = rawNoiseFloor * 0.78F;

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

                // Branchless integer rounding replaces 10x Math.round calls per pixel
                int dx5 = fastRound(cdx * 5.0F);
                int dy5 = fastRound(cdy * 5.0F);
                float flankMean = 0.5F * (coarseRaw[(y + dy5) * w + (x + dx5)]
                        + coarseRaw[(y - dy5) * w + (x - dx5)]);
                if (cNms < flankMean * 1.30F) {
                    continue;
                }

                boolean nearFineEdge = false;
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

                float equivStrength = Math.max(rawNoiseFloor * 1.38F, cNms * 1.08F);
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
        final int w = this.width;
        final int h = this.height;
        final int stride = w + 1;
        final float[] rawMag = this.rawMagBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final float[] intA = this.energyIntegralA;
        final float[] intClip = this.energyIntegralClipped;
        final float[] intB = this.energyIntegralB;
        final float[] intC = this.energyIntegralC;
        final int[] actInt = this.activeCountIntegral;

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
        final int w = this.width;
        final int h = this.height;
        final int stride = w + 1;
        final int coreR = Math.max(1, Math.round(sigmaVal * 1.3F));
        final int localR = Math.max(coreR + 4, Math.round(sigmaVal * 6.2F));
        final int occR = Math.max(8, Math.round(sigmaVal * 9.5F));
        final int sharpR = 3;

        lazyCoreR = coreR;
        lazyLocalR = localR;
        lazyOccR = occR;
        lazyNoiseFloorSq = rawNoiseFloor * rawNoiseFloor;

        final float[] intA = this.energyIntegralA;
        final float[] intClip = this.energyIntegralClipped;
        final int[] actInt = this.activeCountIntegral;
        final float[] nmsMag = this.nmsMagBuf;
        final float[] phase = this.phaseBuf;
        final float[] snrNms = this.workBufA;
        Arrays.fill(snrNms, 0, picsize, 0.0F);

        final float totalMeanGrad = intA[h * stride + w] / Math.max(1, picsize);
        final float globalRefL1 = Math.max(rawNoiseFloor * 1.15F, totalMeanGrad * 1.2533F);
        final float noiseFloorSq = lazyNoiseFloorSq;
        final float globalRefDenom = (float) Math.sqrt(globalRefL1 * globalRefL1 + noiseFloorSq);
        final float minDetailRaw = Math.max(5.0F, rawNoiseFloor * 1.42F);
        final boolean usePhase = this.phaseCongruencyFusion;
        final float phaseWeight = this.phaseBlendWeight;

        float maxNorm = 0.0F;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int ly0 = Math.max(0, y - localR);
            int ly1 = Math.min(h, y + localR + 1);
            int cy0 = Math.max(0, y - coreR);
            int cy1 = Math.min(h, y + coreR + 1);
            int oy0 = Math.max(0, y - occR);
            int oy1 = Math.min(h, y + occR + 1);
            int sy0 = Math.max(0, y - sharpR);
            int sy1 = Math.min(h, y + sharpR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nVal = nmsMag[idx];
                // Lazy snrRaw optimization: skip ~90% of non-NMS pixels completely
                if (nVal == 0.0F) {
                    continue;
                }

                int lx0 = Math.max(0, x - localR);
                int lx1 = Math.min(w, x + localR + 1);
                int cx0 = Math.max(0, x - coreR);
                int cx1 = Math.min(w, x + coreR + 1);
                int ringArea = Math.max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
                float invRingArea = 1.2533F / ringArea;

                float unclippedL1 = (rectSumFloat(intA, stride, lx0, ly0, lx1, ly1)
                        - rectSumFloat(intA, stride, cx0, cy0, cx1, cy1)) * invRingArea;
                float clippedL1 = (rectSumFloat(intClip, stride, lx0, ly0, lx1, ly1)
                        - rectSumFloat(intClip, stride, cx0, cy0, cx1, cy1)) * invRingArea;

                int ox0 = Math.max(0, x - occR);
                int ox1 = Math.min(w, x + occR + 1);
                int occArea = Math.max(1, (ox1 - ox0) * (oy1 - oy0));
                float occupancy = (float) rectSumInt(actInt, stride, ox0, oy0, ox1, oy1) / occArea;

                float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
                float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
                float denom = (float) Math.sqrt(blendedL1 * blendedL1 + noiseFloorSq);

                int sx0 = Math.max(0, x - sharpR);
                int sx1 = Math.min(w, x + sharpR + 1);
                float mean7x7 = rectSumFloat(intA, stride, sx0, sy0, sx1, sy1)
                        / Math.max(1, (sx1 - sx0) * (sy1 - sy0));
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
        float lowSnr = Math.max(snrFloor * 0.64F, highSnr * lowToHighRatio);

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
        final float[] nmsMag = this.nmsMagBuf;
        final float[] phase = this.phaseBuf;
        final int size = this.picsize;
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
            lowThresh = Math.max(noiseFloor * 0.55F, highThresh * lowToHighRatio);
        } else {
            int low = Math.min(threshold1, threshold2);
            int high = Math.max(threshold1, threshold2);
            float scale = maxMag / 255.0F;
            highThresh = high * scale;
            lowThresh = low * scale;
        }

        hysteresisTrackerInitial(nmsMag, highThresh, lowThresh, effectiveMinLen > 1);

        if (gapLinking && maxGapLength > 0) {
            float bridgeMinGrad = Math.min(lowThresh * 0.38F, gradNoiseStd * 1.5F);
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
        final int[] hist = this.otsuHist1024;
        final int bins = hist.length;
        Arrays.fill(hist, 0);
        int total = 0;
        final float candidateGate = floorVal * 0.65F;
        final float scale = (bins - 1) / maxVal;
        final int size = this.picsize;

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
            return Math.max(floorVal * 1.15F, 0.40F * otsuHigh + 0.60F * pctHigh);
        }
        return Math.max(floorVal * 1.15F, pctHigh);
    }

    /**
     * 1D flat-array hysteresis using bit-packed (y << 16) | x stack entries to eliminate IDIV instructions.
     */
    private void hysteresisTrackerInitial(float[] magnitude, float highThreshold,
                                          float lowThreshold, boolean filterTinyDust) {
        final int w = this.width;
        final int h = this.height;
        final byte[] flatMap = this.flatMapBuf;
        final int[] stack = this.stackBuf;
        final int[] comp = this.compBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final float midThresh = 0.5F * (lowThreshold + highThreshold);
        final boolean useAng = this.angularHysteresis;
        final float cosThresh = this.angularCosThreshold;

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
                                        float dot = Math.abs(gcx * dirX[nIdx] + gcy * dirY[nIdx]);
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
                    int maxSpan = Math.max(maxBx - minBx + 1, maxBy - minBy + 1);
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
        final int w = this.width;
        final int h = this.height;
        final byte[] flatMap = this.flatMapBuf;
        final byte[] visited = this.visitedBuf;
        final long[] bitset = this.edgeBitsetBuf;
        final int[] stack = this.stackBuf;
        final int[] comp = this.compBuf;

        Arrays.fill(visited, 0, picsize, (byte) 0);
        final float strongMotifSnr = highThreshold * 1.18F;
        final int words = this.bitsetWords;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            long word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = Long.numberOfTrailingZeros(word);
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
                int maxSpan = Math.max(spanX, spanY);

                boolean keepComponent = false;
                if (compSize >= 4 && maxSpan >= 3) {
                    int freeEnds = countComponentEndpoints(comp, compSize);
                    boolean isClosedLoop = (freeEnds == 0 && spanX >= 3 && spanY >= 3);
                    boolean isCrispSymbolStroke = (peakSnr >= strongMotifSnr && maxSpan >= 4);
                    float meanSnr = sumSnr / compSize;
                    boolean isElongatedArc = (maxSpan >= 4 && maxSpan >= compSize * 0.72F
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
        final int w = this.width;
        final int h = this.height;
        if (w < 3 || h < 3) {
            return;
        }
        final byte[] flatMap = this.flatMapBuf;
        final long[] bitset = this.edgeBitsetBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final int words = this.bitsetWords;

        for (int pass = 0; pass < 2; pass++) {
            boolean preferStrongCheck = (pass == 0);
            for (int wordIdx = 0; wordIdx < words; wordIdx++) {
                long word = bitset[wordIdx];
                if (word == 0L) {
                    continue;
                }
                int baseIdx = wordIdx << 6;
                while (word != 0L) {
                    int bit = Long.numberOfTrailingZeros(word);
                    word &= (word - 1L);
                    int idx = baseIdx + bit;
                    if (idx < w || idx >= picsize - w || flatMap[idx] == 0) {
                        continue;
                    }
                    int x = idx % w;
                    if (x == 0 || x == w - 1) {
                        continue;
                    }

                    boolean n = flatMap[idx - w] != 0;
                    boolean s = flatMap[idx + w] != 0;
                    boolean west = flatMap[idx - 1] != 0;
                    boolean east = flatMap[idx + 1] != 0;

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

                    float normalDot = Math.abs(dirX[orthoIdxA] * dirX[orthoIdxB]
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
        final int w = this.width;
        final int h = this.height;
        final byte[] flatMap = this.flatMapBuf;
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
        final int w = this.width;
        final int h = this.height;
        final int stride = w + 1;
        final int innerR = Math.max(2, Math.round(sigmaVal * 1.6F));
        final int outerR = Math.max(innerR + 3, Math.round(sigmaVal * 4.5F));
        final float[] nmsMag = this.nmsMagBuf;
        final float[] intA = this.energyIntegralA;
        final float[] intB = this.energyIntegralB;
        final float[] intC = this.energyIntegralC;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final float strength = this.surroundStrength;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int oy0 = Math.max(0, y - outerR);
            int oy1 = Math.min(h, y + outerR + 1);
            int iy0 = Math.max(0, y - innerR);
            int iy1 = Math.min(h, y + innerR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nms = nmsMag[idx];
                if (nms == 0.0F) {
                    continue;
                }

                int ox0 = Math.max(0, x - outerR);
                int ox1 = Math.min(w, x + outerR + 1);
                int ix0 = Math.max(0, x - innerR);
                int ix1 = Math.min(w, x + innerR + 1);

                int ringArea = Math.max(1, (ox1 - ox0) * (oy1 - oy0) - (ix1 - ix0) * (iy1 - iy0));

                float ringM = rectSumFloat(intA, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intA, stride, ix0, iy0, ix1, iy1);
                if (ringM <= EPSILON) {
                    continue;
                }

                float ringC = rectSumFloat(intB, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intB, stride, ix0, iy0, ix1, iy1);
                float ringS = rectSumFloat(intC, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intC, stride, ix0, iy0, ix1, iy1);

                float coherence = (float) Math.sqrt(ringC * ringC + ringS * ringS) / (ringM + EPSILON);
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

    private void computeStepAndRidgeResponse(int[] rgbPixels, boolean isColor, float sigmaVal, int maxKernelWidth) {
        final int kWidth = buildDerivativeKernels(sigmaVal, maxKernelWidth,
                gKernelBuf, d1KernelBuf, d2KernelBuf, kernelGainOut);
        lastFilterNoiseGain = kernelGainOut[0];
        final float earlyGate = Math.max(0.4F, lastNoiseStd * lastFilterNoiseGain * 0.40F);
        final int size = this.picsize;

        if (colorEdges && isColor && rgbPixels != null) {
            final float[] gxx = this.rawMagBuf;
            final float[] gyy = this.nmsMagBuf;
            final float[] gxy = this.phaseBuf;
            final int[] ch = this.channelBuf;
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

            final float[] dirX = this.dirXBuf;
            final float[] dirY = this.dirYBuf;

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
                float delta = (float) Math.sqrt(diff * diff + 4.0F * xy * xy);
                float lambdaMax = 0.5F * (xx + yy + delta);
                gxx[i] = (float) Math.sqrt(lambdaMax) * INV_SQRT3;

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

                float invNorm = 1.0F / (float) Math.sqrt(vx * vx + vy * vy + EPSILON);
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

            final float[] dirX = this.dirXBuf;
            final float[] dirY = this.dirYBuf;
            final float[] rawMag = this.rawMagBuf;

            for (int i = 0; i < size; i++) {
                float gx = dirX[i];
                float gy = dirY[i];
                float magSq = gx * gx + gy * gy;
                if (magSq <= EPSILON) {
                    rawMag[i] = 0.0F;
                    dirX[i] = 0.0F;
                    dirY[i] = 0.0F;
                } else {
                    float mag = (float) Math.sqrt(magSq);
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

        final int w = this.width;
        final int h = this.height;
        final float[] nmsMag = this.nmsMagBuf;
        final float[] rawMag = this.rawMagBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final float[] subPix = this.subPixOffsetBuf;
        final float ridgeScale = 0.55F * sigmaVal;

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

                if (Math.abs(hxx) + Math.abs(hyy) + 2.0F * Math.abs(hxy) < 6.0F) {
                    continue;
                }

                if (nmsMag[idx - 1] > 0.0F || nmsMag[idx + 1] > 0.0F
                        || nmsMag[idx - w] > 0.0F || nmsMag[idx + w] > 0.0F) {
                    continue;
                }

                float diff = hxx - hyy;
                float delta = (float) Math.sqrt(diff * diff + 4.0F * hxy * hxy);
                float eig1 = 0.5F * (hxx + hyy + delta);
                float eig2 = 0.5F * (hxx + hyy - delta);

                float domEig = Math.abs(eig1) >= Math.abs(eig2) ? eig1 : eig2;
                float orthoEig = Math.abs(eig1) >= Math.abs(eig2) ? eig2 : eig1;
                float absDom = Math.abs(domEig);

                if (absDom < 4.5F || Math.abs(orthoEig) > absDom * 0.40F) {
                    continue;
                }

                float nx;
                float ny;
                if (Math.abs(eig1) >= Math.abs(eig2)) {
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

                float invNorm = 1.0F / (float) Math.sqrt(nx * nx + ny * ny + EPSILON);
                nx *= invNorm;
                ny *= invNorm;

                float t = -(ridgeRxBuf[idx] * nx + ridgeRyBuf[idx] * ny) / domEig;
                if (Math.abs(t * nx) <= 0.52F && Math.abs(t * ny) <= 0.52F) {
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
        final int w = this.width;
        final int h = this.height;
        final int stride = w + 1;
        final long[] lumInt = this.lumIntegralBuf;
        final float[] nmsMag = this.nmsMagBuf;
        final float[] phase = this.phaseBuf;

        final int maxR = PC_RADII[PC_RADII.length - 1];
        final float pcNoiseThreshold = Math.max(2.2F, noiseFloor * 1.25F) * PC_RADII.length;

        final float[] invSideArea = new float[PC_RADII.length];
        final float[] invCenterArea = new float[PC_RADII.length];
        for (int s = 0; s < PC_RADII.length; s++) {
            int r = PC_RADII[s];
            int hr = r >> 1;
            invSideArea[s] = 1.0F / (r * (2 * r + 1));
            invCenterArea[s] = 1.0F / ((2 * hr + 1) * (2 * hr + 1));
        }

        Arrays.fill(phase, 0, picsize, 0.0F);

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            boolean yInner = y >= maxR && y < h - maxR - 1;

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                if (nmsMag[idx] == 0.0F) {
                    continue;
                }

                boolean safeInterior = yInner && x >= maxR && x < w - maxR - 1;
                float sumOddX = 0.0F;
                float sumOddY = 0.0F;
                float sumEven = 0.0F;
                float sumAmp = 0.0F;

                if (safeInterior) {
                    for (int s = 0; s < PC_RADII.length; s++) {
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

                        float amp = (float) Math.sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                } else {
                    for (int s = 0; s < PC_RADII.length; s++) {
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

                        float amp = (float) Math.sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                }

                float totalEnergy = (float) Math.sqrt(sumOddX * sumOddX + sumOddY * sumOddY + sumEven * sumEven);
                float netEnergy = totalEnergy - pcNoiseThreshold;
                if (netEnergy > 0.0F && sumAmp > EPSILON) {
                    float pc = netEnergy / (sumAmp + 2.0F);
                    phase[idx] = pc > 1.0F ? 1.0F : pc;
                }
            }
        }
    }

    private void convolveVerticalIntToFloat(int[] src, float[] dst, float[] gKernel, int kWidth) {
        final int w = this.width;
        final int h = this.height;
        final float g0 = gKernel[0];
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
        final int w = this.width;
        final int h = this.height;
        final float g0 = gKernel[0];
        final boolean wideEnough = w > 2 * kWidth;
        final int rightStart = w - kWidth;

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
        final int w = this.width;
        final int h = this.height;
        final boolean wideEnough = w > 2 * kWidth;
        final int rightStart = w - kWidth;
        final float[] rowDx = this.dirXBuf;
        final float[] rowDy = this.dirYBuf;

        for (int tileY = 0; tileY < h; tileY += TILE_ROWS) {
            int tileEnd = Math.min(h, tileY + TILE_ROWS);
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
        final int w = this.width;
        final int h = this.height;
        final float g0 = gKernel[0];
        final boolean wideEnough = w > 2 * kWidth;
        final int rightStart = w - kWidth;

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
        final int w = this.width;
        final int h = this.height;
        final boolean wideEnough = w > 2 * kWidth;
        final int rightStart = w - kWidth;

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
        final int w = this.width;
        final int h = this.height;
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
        final int w = this.width;
        final int h = this.height;
        final float d0 = d2Kernel[0];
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
            d1AbsSum += Math.abs(d1Kernel[k]);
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
        outNoiseGain[0] = (float) Math.sqrt(gNormSq * dNormSq);
        return kWidth;
    }

    private void nonMaxSuppressionDevernay(float[] dirX, float[] dirY, float[] rawMag,
                                           float[] nmsMag, float[] subPixOffset, float earlyGate) {
        final int w = this.width;
        final int h = this.height;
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
                float ax = Math.abs(gx);
                float ay = Math.abs(gy);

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
                    if (Math.abs(quadDenom) > EPSILON) {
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
        int bins = hist.length;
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
            } else if (Math.abs(betweenVar - maxVariance) <= 1e-9) {
                bestEnd = b;
            }
        }
        return (0.5F * (bestStart + bestEnd)) / scale;
    }

    private static float percentileFromHistogram(int[] hist, int total, float scale, float percentile) {
        int target = (int) (total * percentile);
        int cum = 0;
        for (int b = 0; b < hist.length; b++) {
            cum += hist[b];
            if (cum >= target) {
                return b / scale;
            }
        }
        return (hist.length - 1) / scale;
    }

    private void inferImageStatistics(int[] lum) {
        final int w = this.width;
        final int h = this.height;
        if (w < 3 || h < 3) {
            lastNoiseStd = 0.5F;
            lastEdgeDensity = 0.05F;
            lastEffectiveSigma = sigma;
            lastEffectiveHighPercentile = highPercentile;
            return;
        }

        int step = Math.max(1, Math.min(w, h) / 256);
        final int[] lapHist = this.lapHistBuf;
        final int[] gradHist = this.gradHistBuf;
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

                int lap = Math.abs(nw + ne + sw + se + 4 * c - 2 * (n + s + west + east));
                lapHist[lap]++;

                int gx = east - west;
                int gy = s - n;
                int mag = (int) (Math.sqrt(gx * gx + gy * gy) * 0.5);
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
        for (int i = 0; i < lapHist.length; i++) {
            cum += lapHist[i];
            if (cum >= halfSamples) {
                medianLap = i;
                break;
            }
        }
        lastNoiseStd = medianLap / 4.04694F;

        double diagonal = Math.sqrt((double) w * w + (double) h * h);
        float resSigma = (float) Math.pow(diagonal / 1000.0, 0.42);
        resSigma = Math.max(0.85F, Math.min(2.00F, resSigma));
        float noiseBoost = lastNoiseStd > 2.0F ? (lastNoiseStd - 2.0F) * 0.14F : 0.0F;
        lastEffectiveSigma = Math.max(0.85F, Math.min(2.80F, resSigma + noiseBoost));

        int noiseGateBin = Math.min(510, Math.max(10, Math.round(lastNoiseStd * 4.5F)));
        int strongGradPixels = 0;
        for (int b = noiseGateBin + 1; b < gradHist.length; b++) {
            strongGradPixels += gradHist[b];
        }

        lastEdgeDensity = (float) strongGradPixels / sampleCount;
        float computedPct = 0.85F - (lastEdgeDensity * 0.62F);
        lastEffectiveHighPercentile = Math.max(0.63F, Math.min(0.87F, computedPct));
    }

    /**
     * Sparse 64-bit bitset endpoint discovery with lazy on-demand SNR bridge validation.
     */
    private void linkEndpointGapsAndJunctions(float minBridgeVal, int maxGap) {
        final int w = this.width;
        final int h = this.height;
        if (w < 5 || h < 5) {
            return;
        }

        final byte[] flatMap = this.flatMapBuf;
        final long[] bitset = this.edgeBitsetBuf;
        final float[] dirX = this.dirXBuf;
        final float[] dirY = this.dirYBuf;
        final int words = this.bitsetWords;
        int endpointCount = 0;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            long word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = Long.numberOfTrailingZeros(word);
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

                boolean isEndpoint = (nCount == 1)
                        || (nCount == 2 && (Math.abs(sumNx) + Math.abs(sumNy) >= 3));
                if (!isEndpoint) {
                    continue;
                }

                int immediateBackX = x + (nCount == 1 ? sumNx : Integer.signum(sumNx));
                int immediateBackY = y + (nCount == 1 ? sumNy : Integer.signum(sumNy));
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

                if (endpointCount >= endXBuf.length) {
                    int newCap = endXBuf.length * 2;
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
        final int baseSearchRadius = maxGap + 1;
        final int maxSearchRadius = tJunctionSnapping ? maxGap + 2 : baseSearchRadius;

        for (int i = 0; i < endpointCount; i++) {
            int ex = endXBuf[i];
            int ey = endYBuf[i];
            int bx = backXBuf[i];
            int by = backYBuf[i];
            float vx = endDirXBuf[i];
            float vy = endDirYBuf[i];
            float invNorm = 1.0F / (float) Math.sqrt(vx * vx + vy * vy);
            vx *= invNorm;
            vy *= invNorm;

            int bestTx = -1;
            int bestTy = -1;
            float bestScore = -1.0F;

            int minY = Math.max(0, ey - maxSearchRadius);
            int maxY = Math.min(h - 1, ey + maxSearchRadius);
            int minX = Math.max(0, ex - maxSearchRadius);
            int maxX = Math.min(w - 1, ex + maxSearchRadius);

            for (int ty = minY; ty <= maxY; ty++) {
                int tyOff = ty * w;
                for (int tx = minX; tx <= maxX; tx++) {
                    if (flatMap[tyOff + tx] == 0) {
                        continue;
                    }

                    int dx = tx - ex;
                    int dy = ty - ey;
                    int chebyshevDist = Math.max(Math.abs(dx), Math.abs(dy));
                    if (chebyshevDist < 2 || chebyshevDist > maxSearchRadius) {
                        continue;
                    }

                    float dist = (float) Math.sqrt(dx * dx + dy * dy);
                    float cosAngle = (dx * vx + dy * vy) / dist;

                    int tIdx = tyOff + tx;
                    float wallNormalAlign = Math.abs(vx * dirX[tIdx] + vy * dirY[tIdx]);
                    boolean isTJunctionCandidate = tJunctionSnapping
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

    private boolean isValidBridge(int x0, int y0, int backX, int backY, int x1, int y1,
                                  float minVal, boolean isTJunction) {
        final int w = this.width;
        final int h = this.height;
        final byte[] flatMap = this.flatMapBuf;

        int dx = Math.abs(x1 - x0);
        int dy = Math.abs(y1 - y0);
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
            if (innerCount == 0 && Math.abs(cx - backX) <= 1 && Math.abs(cy - backY) <= 1) {
                return false;
            }

            boolean nearTarget = Math.abs(cx - x1) <= 1 && Math.abs(cy - y1) <= 1;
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
        final int w = this.width;
        int dx = Math.abs(x1 - x0);
        int dy = Math.abs(y1 - y0);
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
            if (count < outBuffer.length) {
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
        int cx0 = Math.max(0, Math.min(width - 1, x0));
        int cy0 = Math.max(0, Math.min(height - 1, y0));
        int cx1 = Math.max(cx0 + 1, Math.min(width, x1));
        int cy1 = Math.max(cy0 + 1, Math.min(height, y1));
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
        return (float) Math.exp(-(x * x) / (2.0F * sigmaVal * sigmaVal));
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
    public byte[] getFlatEdgeMap() {
        return flatMapBuf;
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

    public boolean isAutoSigma() {
        return autoSigma;
    }

    public void setAutoSigma(boolean autoSigma) {
        this.autoSigma = autoSigma;
    }

    public boolean isAutoThreshold() {
        return autoThreshold;
    }

    public void setAutoThreshold(boolean autoThreshold) {
        this.autoThreshold = autoThreshold;
    }

    public boolean isAutoHighPercentile() {
        return autoHighPercentile;
    }

    public void setAutoHighPercentile(boolean autoHighPercentile) {
        this.autoHighPercentile = autoHighPercentile;
    }

    public boolean isUseOtsuThreshold() {
        return useOtsuThreshold;
    }

    public void setUseOtsuThreshold(boolean useOtsuThreshold) {
        this.useOtsuThreshold = useOtsuThreshold;
    }

    public boolean isSpatialAdaptation() {
        return spatialAdaptation;
    }

    public void setSpatialAdaptation(boolean spatialAdaptation) {
        this.spatialAdaptation = spatialAdaptation;
    }

    public boolean isColorEdges() {
        return colorEdges;
    }

    public void setColorEdges(boolean colorEdges) {
        this.colorEdges = colorEdges;
    }

    public boolean isSpeckleFilter() {
        return speckleFilter;
    }

    public void setSpeckleFilter(boolean speckleFilter) {
        this.speckleFilter = speckleFilter;
    }

    public boolean isGapLinking() {
        return gapLinking;
    }

    public void setGapLinking(boolean gapLinking) {
        this.gapLinking = gapLinking;
    }

    public boolean isTJunctionSnapping() {
        return tJunctionSnapping;
    }

    public void setTJunctionSnapping(boolean tJunctionSnapping) {
        this.tJunctionSnapping = tJunctionSnapping;
    }

    public boolean isTopologicalThinning() {
        return topologicalThinning;
    }

    public void setTopologicalThinning(boolean topologicalThinning) {
        this.topologicalThinning = topologicalThinning;
    }

    public boolean isCoarseMistySupport() {
        return coarseMistySupport;
    }

    public void setCoarseMistySupport(boolean coarseMistySupport) {
        this.coarseMistySupport = coarseMistySupport;
    }

    public boolean isRidgeDetection() {
        return ridgeDetection;
    }

    public void setRidgeDetection(boolean ridgeDetection) {
        this.ridgeDetection = ridgeDetection;
    }

    public boolean isAngularHysteresis() {
        return angularHysteresis;
    }

    public void setAngularHysteresis(boolean angularHysteresis) {
        this.angularHysteresis = angularHysteresis;
    }

    public boolean isPhaseCongruencyFusion() {
        return phaseCongruencyFusion;
    }

    public void setPhaseCongruencyFusion(boolean phaseCongruencyFusion) {
        this.phaseCongruencyFusion = phaseCongruencyFusion;
    }

    public boolean isSurroundSuppression() {
        return surroundSuppression;
    }

    public void setSurroundSuppression(boolean surroundSuppression) {
        this.surroundSuppression = surroundSuppression;
    }

    public float getAngularCosThreshold() {
        return angularCosThreshold;
    }

    public void setAngularCosThreshold(float angularCosThreshold) {
        this.angularCosThreshold = Math.max(0.0F, Math.min(0.99F, angularCosThreshold));
    }

    public float getSurroundStrength() {
        return surroundStrength;
    }

    public void setSurroundStrength(float surroundStrength) {
        this.surroundStrength = Math.max(0.0F, Math.min(1.5F, surroundStrength));
    }

    public float getPhaseBlendWeight() {
        return phaseBlendWeight;
    }

    public void setPhaseBlendWeight(float phaseBlendWeight) {
        this.phaseBlendWeight = Math.max(0.0F, Math.min(1.0F, phaseBlendWeight));
    }

    public int getMaxGapLength() {
        return maxGapLength;
    }

    public void setMaxGapLength(int maxGapLength) {
        this.maxGapLength = Math.max(0, Math.min(6, maxGapLength));
    }

    public int getMinEdgeLength() {
        return minEdgeLength;
    }

    public void setMinEdgeLength(int minEdgeLength) {
        this.minEdgeLength = Math.max(0, minEdgeLength);
    }

    public float getHighPercentile() {
        return highPercentile;
    }

    public void setHighPercentile(float highPercentile) {
        this.highPercentile = Math.max(0.05F, Math.min(0.99F, highPercentile));
        this.autoHighPercentile = false;
    }

    public float getLowToHighRatio() {
        return lowToHighRatio;
    }

    public void setLowToHighRatio(float lowToHighRatio) {
        this.lowToHighRatio = Math.max(0.05F, Math.min(0.95F, lowToHighRatio));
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
}