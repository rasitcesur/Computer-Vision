

import java.util.Arrays;

/**
 * Adaptive Noise Removal (ANR) engine with structure-gated filtering,
 * multi-scale Laplacian-MAD + Poisson-Gaussian noise estimation,
 * directional heteroscedastic Wiener smoothing, and O(1) residual rollback.
 */
public final class AdaptiveNoiseRemoval {

    private static final float EPS = 1e-12f;
    private static final float NORM_LAP = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)

    // ========================================================================
    // 1. Data Structures (SoA / Planar Layout)
    // ========================================================================

    /** Internal [0.0, 1.0] normalized planar image representation. */
    public static final class PlanarImage {
        public int width;
        public int height;
        public int channels;
        public float[][] planes;

        public void allocate(int w, int h, int c) {
            this.width = w;
            this.height = h;
            this.channels = c;
            int n = w * h;
            if (planes == null || planes.length != c) {
                planes = new float[c][];
            }
            for (int i = 0; i < c; i++) {
                if (planes[i] == null || planes[i].length != n) {
                    planes[i] = new float[n];
                }
            }
        }
    }

    public static final class NoiseEstimationConfig {
        public boolean enableMultiscaleCorrelation = true;
        public boolean enablePoissonGaussian = true;
        public int localWindowRadius = 2;
    }

    public static final class StructuralConfig {
        public boolean useProxyPreclean = true;
        public float weightEdge = 1.0f;
        public float weightTexture = 0.85f;
        public float weightRidge = 1.0f;
    }

    public static final class RollbackConfig {
        public boolean enabled = true;
        public int windowRadius = 2;
        public float tauGrad = 0.30f;
        public float tauAuto = 0.25f;
        public float cGrad = 0.5f;
        public float cAuto = 0.5f;
        public float maxRollbackGamma = 0.85f;
        public float sharpnessExpP = 1.5f;
        public int maxIterations = 2;
        public float stopLeakageRatio = 0.01f;
    }

    public static final class EnhancementConfig {
        public boolean enableNoiseAwareClahe = false;
        public float claheMaxClipLimit = 3.0f;
        public float claheNoiseSensitivityK = 4.0f;
        public boolean enableAdaptiveSharpening = false;
        public float sharpeningMaxGain = 0.60f;
        public boolean clampLocalExtrema = true;
    }

    public static final class Config {
        public boolean processInYcbcr = true;
        public float chromaSmoothingBoost = 1.25f;
        public boolean exportDiagnosticMaps = false;
        public final NoiseEstimationConfig noise = new NoiseEstimationConfig();
        public final StructuralConfig structure = new StructuralConfig();
        public final RollbackConfig rollback = new RollbackConfig();
        public final EnhancementConfig enhancement = new EnhancementConfig();
    }

    public static final class ConfidenceMaps {
        public float[] noise;
        public float[] edge;
        public float[] texture;
        public float[] ridge;
        public float[] impulseMask;

        void allocate(int n) {
            if (noise == null || noise.length != n) {
                noise = new float[n];
                edge = new float[n];
                texture = new float[n];
                ridge = new float[n];
                impulseMask = new float[n];
            }
        }
    }

    public static final class StructureTensorMaps {
        public float[] gradX;
        public float[] gradY;
        public float[] orientation;
        public float[] tangentX;
        public float[] tangentY;
        public float[] coherence;

        void allocate(int n) {
            if (gradX == null || gradX.length != n) {
                gradX = new float[n];
                gradY = new float[n];
                orientation = new float[n];
                tangentX = new float[n];
                tangentY = new float[n];
                coherence = new float[n];
            }
        }
    }

    /** Shared intermediate analysis context reusable between AED and ANR. */
    public static final class ImageAnalysisCore {
        public int width;
        public int height;
        public boolean isPopulated;

        public float[] localMean;
        public float[] localVar;
        public float[] localSigmaN2;

        public final StructureTensorMaps tensor = new StructureTensorMaps();
        public final ConfidenceMaps confidence = new ConfidenceMaps();

        public float globalSigmaN;
        public float poissonA;
        public float gaussianB;
        public float baselineAutocorrRho0;

        public void allocate(int w, int h) {
            this.width = w;
            this.height = h;
            int n = w * h;
            if (localMean == null || localMean.length != n) {
                localMean = new float[n];
                localVar = new float[n];
                localSigmaN2 = new float[n];
            }
            tensor.allocate(n);
            confidence.allocate(n);
        }
    }

    public static final class Diagnostics {
        public float estimatedGlobalSigma;
        public float poissonA;
        public float gaussianB;
        public float baselineAutocorrRho0;
        public float impulsePixelRatio;
        public float rollbackPixelRatio;
        public int iterationsExecuted;
        public double elapsedMs;
    }

    public static final class Result {
        public final PlanarImage denoised = new PlanarImage();
        public final Diagnostics diagnostics = new Diagnostics();
        public float[] noiseMap;
        public float[] rollbackBetaMap;
        public ConfidenceMaps confidenceMaps;
    }

    // ========================================================================
    // 2. Reusable Zero-Allocation Workspace
    // ========================================================================

    private static final class Workspace {
        int width;
        int height;

        float[] proxyY, origCopy, impulseOut, wienerOut, denoisedTmp, lambdaMap, betaMap;
        float[] scratch, accRow;
        float[] rBuf, sumR, rTilde, dotRD, nrmR2, nrmD2, sumDot, sumNR2, sumND2;
        float[] r2, sumR2, prodShift, sumCov, maxAbsCov;
        float[] jxx, jxy, jyy, sJxx, sJxy, sJyy;
        float[] convertBuf;
        final ImageAnalysisCore internalCore = new ImageAnalysisCore();

        void ensure(int w, int h) {
            if (width == w && height == h) {
                return;
            }
            width = w;
            height = h;
            int n = w * h;

            proxyY = new float[n];
            origCopy = new float[n];
            impulseOut = new float[n];
            wienerOut = new float[n];
            denoisedTmp = new float[n];
            lambdaMap = new float[n];
            betaMap = new float[n];

            scratch = new float[n];
            accRow = new float[w];
            rBuf = new float[n];
            sumR = new float[n];
            rTilde = new float[n];
            dotRD = new float[n];
            nrmR2 = new float[n];
            nrmD2 = new float[n];
            sumDot = new float[n];
            sumNR2 = new float[n];
            sumND2 = new float[n];
            r2 = new float[n];
            sumR2 = new float[n];
            prodShift = new float[n];
            sumCov = new float[n];
            maxAbsCov = new float[n];

            jxx = new float[n];
            jxy = new float[n];
            jyy = new float[n];
            sJxx = new float[n];
            sJxy = new float[n];
            sJyy = new float[n];
        }
    }

    // ========================================================================
    // 3. Fields and Constructors
    // ========================================================================

    private Config config;
    private final Workspace ws = new Workspace();

    public AdaptiveNoiseRemoval() {
        this(new Config());
    }

    public AdaptiveNoiseRemoval(Config config) {
        this.config = (config != null) ? config : new Config();
    }

    public void setConfig(Config config) {
        if (config != null) {
            this.config = config;
        }
    }

    public Config getConfig() {
        return config;
    }

    // ========================================================================
    // 4. Public Processing API (8-bit, 16-bit, float32)
    // ========================================================================

    /** Processes an unsigned 8-bit interleaved grayscale or RGB image. */
    public Result process(byte[] input, int width, int height, int channels, int strideElems) {
        int stride = (strideElems > 0) ? strideElems : (width * channels);
        int rowElems = width * channels;
        int total = rowElems * height;
        if (ws.convertBuf == null || ws.convertBuf.length < total) {
            ws.convertBuf = new float[total];
        }
        final float inv255 = 1.0f / 255.0f;
        for (int y = 0; y < height; y++) {
            int srcOff = y * stride;
            int dstOff = y * rowElems;
            for (int i = 0; i < rowElems; i++) {
                ws.convertBuf[dstOff + i] = (input[srcOff + i] & 0xFF) * inv255;
            }
        }
        return process(ws.convertBuf, width, height, channels, 0);
    }

    /** Processes an unsigned 16-bit interleaved image with configurable max sensor value. */
    public Result process(short[] input, int width, int height, int channels, int strideElems, int maxValue) {
        int stride = (strideElems > 0) ? strideElems : (width * channels);
        int rowElems = width * channels;
        int total = rowElems * height;
        if (ws.convertBuf == null || ws.convertBuf.length < total) {
            ws.convertBuf = new float[total];
        }
        final float invMax = (maxValue > 0) ? (1.0f / maxValue) : (1.0f / 65535.0f);
        for (int y = 0; y < height; y++) {
            int srcOff = y * stride;
            int dstOff = y * rowElems;
            for (int i = 0; i < rowElems; i++) {
                ws.convertBuf[dstOff + i] = clampf((input[srcOff + i] & 0xFFFF) * invMax, 0.0f, 1.0f);
            }
        }
        return process(ws.convertBuf, width, height, channels, 0);
    }

    /** Processes a [0.0, 1.0] float32 interleaved grayscale or RGB image. */
    public Result process(float[] input, int width, int height, int channels, int strideElems) {
        ws.internalCore.isPopulated = false;
        return processWithCore(input, width, height, channels, strideElems, ws.internalCore);
    }

    /** Populates noise and structural analysis maps without running filtering. */
    public void analyzeOnly(float[] input, int width, int height, int channels, int strideElems,
                            ImageAnalysisCore core) {
        if (width <= 0 || height <= 0 || input == null) {
            return;
        }
        ws.ensure(width, height);
        core.allocate(width, height);

        PlanarImage planar = new PlanarImage();
        normalizeToPlanar(input, width, height, channels, strideElems, planar);
        if (channels == 3 && config.processInYcbcr) {
            convertRgbToYcbcr(planar);
        }

        float[] yPlane = planar.planes[0];
        if (config.structure.useProxyPreclean) {
            buildAnalysisProxy(yPlane, ws.proxyY, width, height);
        } else {
            System.arraycopy(yPlane, 0, ws.proxyY, 0, yPlane.length);
        }

        estimateNoiseStatistics(yPlane, core);
        if (config.noise.enablePoissonGaussian) {
            estimatePoissonGaussianParams(yPlane, core);
        }
        computeStructuralConfidence(ws.proxyY, core);
        core.isPopulated = true;
    }

    /** Processes a float32 image reusing or populating a shared ImageAnalysisCore. */
    public Result processWithCore(float[] input, int width, int height, int channels, int strideElems,
                                  ImageAnalysisCore sharedCore) {
        long tStart = System.nanoTime();
        Result res = new Result();
        if (width <= 0 || height <= 0 || input == null) {
            return res;
        }

        ws.ensure(width, height);
        res.denoised.allocate(width, height, channels);
        normalizeToPlanar(input, width, height, channels, strideElems, res.denoised);

        boolean useYcbcr = (channels == 3 && config.processInYcbcr);
        if (useYcbcr) {
            convertRgbToYcbcr(res.denoised);
        }

        if (!sharedCore.isPopulated || sharedCore.width != width || sharedCore.height != height) {
            sharedCore.allocate(width, height);
            float[] yPlane = res.denoised.planes[0];
            if (config.structure.useProxyPreclean) {
                buildAnalysisProxy(yPlane, ws.proxyY, width, height);
            } else {
                System.arraycopy(yPlane, 0, ws.proxyY, 0, yPlane.length);
            }
            estimateNoiseStatistics(yPlane, sharedCore);
            if (config.noise.enablePoissonGaussian) {
                estimatePoissonGaussianParams(yPlane, sharedCore);
            }
            computeStructuralConfidence(ws.proxyY, sharedCore);
            sharedCore.isPopulated = true;
        }

        int n = width * height;
        float finalRollbackRatio = 0.0f;
        int executedIters = 0;

        for (int ch = 0; ch < channels; ch++) {
            float[] plane = res.denoised.planes[ch];
            float strengthScale = (useYcbcr && ch > 0) ? config.chromaSmoothingBoost : 1.0f;

            System.arraycopy(plane, 0, ws.origCopy, 0, n);
            detectAndFilterImpulse(ws.origCopy, ws.impulseOut, sharedCore);
            applyDirectionalWiener(ws.impulseOut, sharedCore, ws.wienerOut, strengthScale);

            int maxIt = config.rollback.enabled ? Math.max(1, config.rollback.maxIterations) : 1;
            for (int it = 0; it < maxIt; it++) {
                if (it == 0) {
                    applyStructureGatedFusion(ws.impulseOut, ws.wienerOut, sharedCore,
                            ws.lambdaMap, ws.denoisedTmp, strengthScale);
                } else {
                    for (int i = 0; i < n; i++) {
                        ws.denoisedTmp[i] = ws.impulseOut[i] +
                                ws.lambdaMap[i] * (ws.wienerOut[i] - ws.impulseOut[i]);
                    }
                }

                if (config.rollback.enabled && ch == 0) {
                    finalRollbackRatio = verifyAndRollback(ws.origCopy, ws.denoisedTmp, sharedCore,
                            ws.lambdaMap, ws.betaMap, plane);
                    executedIters = it + 1;
                    if (finalRollbackRatio <= config.rollback.stopLeakageRatio) {
                        break;
                    }
                } else {
                    System.arraycopy(ws.denoisedTmp, 0, plane, 0, n);
                    if (ch == 0) {
                        executedIters = 1;
                    }
                    break;
                }
            }
        }

        if (config.enhancement.enableNoiseAwareClahe) {
            applyNoiseAwareClahe(res.denoised.planes[0], sharedCore);
        }
        if (config.enhancement.enableAdaptiveSharpening) {
            applyAdaptiveSharpening(res.denoised.planes[0], sharedCore);
        }
        if (useYcbcr) {
            convertYcbcrToRgb(res.denoised);
        }

        int impulseCnt = 0;
        for (int i = 0; i < n; i++) {
            if (sharedCore.confidence.impulseMask[i] > 0.5f) {
                impulseCnt++;
            }
        }

        res.diagnostics.estimatedGlobalSigma = sharedCore.globalSigmaN;
        res.diagnostics.poissonA = sharedCore.poissonA;
        res.diagnostics.gaussianB = sharedCore.gaussianB;
        res.diagnostics.baselineAutocorrRho0 = sharedCore.baselineAutocorrRho0;
        res.diagnostics.impulsePixelRatio = (float) impulseCnt / n;
        res.diagnostics.rollbackPixelRatio = finalRollbackRatio;
        res.diagnostics.iterationsExecuted = executedIters;
        res.diagnostics.elapsedMs = (System.nanoTime() - tStart) * 1e-6;

        if (config.exportDiagnosticMaps) {
            res.noiseMap = Arrays.copyOf(sharedCore.localSigmaN2, n);
            res.rollbackBetaMap = Arrays.copyOf(ws.betaMap, n);
            res.confidenceMaps = new ConfidenceMaps();
            res.confidenceMaps.noise = Arrays.copyOf(sharedCore.confidence.noise, n);
            res.confidenceMaps.edge = Arrays.copyOf(sharedCore.confidence.edge, n);
            res.confidenceMaps.texture = Arrays.copyOf(sharedCore.confidence.texture, n);
            res.confidenceMaps.ridge = Arrays.copyOf(sharedCore.confidence.ridge, n);
            res.confidenceMaps.impulseMask = Arrays.copyOf(sharedCore.confidence.impulseMask, n);
        }

        return res;
    }

    // ========================================================================
    // 5. Color Space & Input Normalization
    // ========================================================================

    private static void normalizeToPlanar(float[] input, int w, int h, int c, int strideElems,
                                          PlanarImage out) {
        int stride = (strideElems > 0) ? strideElems : (w * c);
        out.allocate(w, h, c);
        if (c == 1) {
            float[] p0 = out.planes[0];
            for (int y = 0; y < h; y++) {
                int sOff = y * stride;
                int dOff = y * w;
                for (int x = 0; x < w; x++) {
                    p0[dOff + x] = clampf(input[sOff + x], 0.0f, 1.0f);
                }
            }
        } else if (c == 3) {
            float[] p0 = out.planes[0];
            float[] p1 = out.planes[1];
            float[] p2 = out.planes[2];
            for (int y = 0; y < h; y++) {
                int sOff = y * stride;
                int dOff = y * w;
                for (int x = 0; x < w; x++) {
                    p0[dOff + x] = clampf(input[sOff + 3 * x], 0.0f, 1.0f);
                    p1[dOff + x] = clampf(input[sOff + 3 * x + 1], 0.0f, 1.0f);
                    p2[dOff + x] = clampf(input[sOff + 3 * x + 2], 0.0f, 1.0f);
                }
            }
        }
    }

    private static void convertRgbToYcbcr(PlanarImage img) {
        float[] r = img.planes[0], g = img.planes[1], b = img.planes[2];
        int n = img.width * img.height;
        for (int i = 0; i < n; i++) {
            float rv = r[i], gv = g[i], bv = b[i];
            r[i] = 0.299f * rv + 0.587f * gv + 0.114f * bv;
            g[i] = -0.168736f * rv - 0.331264f * gv + 0.5f * bv + 0.5f;
            b[i] = 0.5f * rv - 0.418688f * gv - 0.081312f * bv + 0.5f;
        }
    }

    private static void convertYcbcrToRgb(PlanarImage img) {
        float[] yp = img.planes[0], cbp = img.planes[1], crp = img.planes[2];
        int n = img.width * img.height;
        for (int i = 0; i < n; i++) {
            float y = yp[i];
            float cb = cbp[i] - 0.5f;
            float cr = crp[i] - 0.5f;
            yp[i] = clampf(y + 1.402f * cr, 0.0f, 1.0f);
            cbp[i] = clampf(y - 0.344136f * cb - 0.714136f * cr, 0.0f, 1.0f);
            crp[i] = clampf(y + 1.772f * cb, 0.0f, 1.0f);
        }
    }

    // ========================================================================
    // 6. Analysis Proxy, Noise Estimation & Structural Confidence
    // ========================================================================

    private static void buildAnalysisProxy(float[] srcY, float[] proxyY, int w, int h) {
        float[] win = new float[9];
        for (int y = 0; y < h; y++) {
            int y0 = clampi(y - 1, 0, h - 1) * w;
            int y1 = y * w;
            int y2 = clampi(y + 1, 0, h - 1) * w;
            for (int x = 0; x < w; x++) {
                int x0 = clampi(x - 1, 0, w - 1);
                int x2 = clampi(x + 1, 0, w - 1);
                win[0] = srcY[y0 + x0]; win[1] = srcY[y0 + x]; win[2] = srcY[y0 + x2];
                win[3] = srcY[y1 + x0]; win[4] = srcY[y1 + x]; win[5] = srcY[y1 + x2];
                win[6] = srcY[y2 + x0]; win[7] = srcY[y2 + x]; win[8] = srcY[y2 + x2];
                proxyY[y1 + x] = median9(win);
            }
        }
    }

    private void estimateNoiseStatistics(float[] srcY, ImageAnalysisCore core) {
        int w = core.width, h = core.height, n = w * h;
        int r = config.noise.localWindowRadius;
        float invN = 1.0f / ((2 * r + 1) * (2 * r + 1));

        boxSum2D(srcY, ws.scratch, core.localMean, w, h, r);
        for (int i = 0; i < n; i++) {
            core.localMean[i] *= invN;
            ws.r2[i] = srcY[i] * srcY[i];
        }
        boxSum2D(ws.r2, ws.scratch, core.localVar, w, h, r);
        for (int i = 0; i < n; i++) {
            float m = core.localMean[i];
            core.localVar[i] = Math.max(0.0f, core.localVar[i] * invN - m * m);
        }

        int cap1 = Math.max(1, (h / 2) * (w / 2));
        float[] absLap = new float[cap1];
        int cnt1 = 0;
        for (int y = 1; y < h - 1; y += 2) {
            int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
            for (int x = 1; x < w - 1; x += 2) {
                float lap = srcY[ru + x] + srcY[rd + x] + srcY[rc + x - 1] + srcY[rc + x + 1] - 4.0f * srcY[rc + x];
                absLap[cnt1++] = Math.abs(lap);
            }
        }
        float sigmaS1 = medianSlice(absLap, cnt1) / NORM_LAP;

        float corrFactor = 1.0f;
        if (config.noise.enableMultiscaleCorrelation && w >= 16 && h >= 16) {
            float[] absLap2 = new float[Math.max(1, (h / 4) * (w / 4))];
            int cnt2 = 0;
            for (int y = 2; y < h - 2; y += 4) {
                int ru = (y - 2) * w, rc = y * w, rd = (y + 2) * w;
                for (int x = 2; x < w - 2; x += 4) {
                    float lap = srcY[ru + x] + srcY[rd + x] + srcY[rc + x - 2] + srcY[rc + x + 2] - 4.0f * srcY[rc + x];
                    absLap2[cnt2++] = Math.abs(lap);
                }
            }
            float sigmaS2 = medianSlice(absLap2, cnt2) / NORM_LAP;
            if (sigmaS1 > 1e-6f && sigmaS2 > sigmaS1) {
                corrFactor = clampf(sigmaS2 / sigmaS1, 1.0f, 2.0f);
                core.baselineAutocorrRho0 = clampf(1.0f - (sigmaS1 / sigmaS2), 0.0f, 0.4f);
            } else {
                core.baselineAutocorrRho0 = 0.0f;
            }
        }

        core.globalSigmaN = sigmaS1 * corrFactor;
        core.poissonA = 0.0f;
        core.gaussianB = core.globalSigmaN * core.globalSigmaN;
        Arrays.fill(core.localSigmaN2, core.gaussianB);
    }

    private static void estimatePoissonGaussianParams(float[] srcY, ImageAnalysisCore core) {
        int w = core.width, h = core.height;
        int block = 16;
        if (w < block * 2 || h < block * 2) {
            return;
        }
        int maxBlocks = (w / block) * (h / block);
        float[] means = new float[maxBlocks];
        float[] vars = new float[maxBlocks];
        int count = 0;
        double inv = 1.0 / (block * block);

        for (int by = 0; by + block <= h; by += block) {
            for (int bx = 0; bx + block <= w; bx += block) {
                double sum = 0.0, sum2 = 0.0;
                for (int y = by; y < by + block; y++) {
                    int row = y * w;
                    for (int x = bx; x < bx + block; x++) {
                        double v = srcY[row + x];
                        sum += v;
                        sum2 += v * v;
                    }
                }
                float m = (float) (sum * inv);
                float v = (float) Math.max(0.0, sum2 * inv - m * m);
                if (m > 0.03f && m < 0.97f) {
                    means[count] = m;
                    vars[count] = v;
                    count++;
                }
            }
        }
        if (count < 12) {
            return;
        }

        Integer[] order = new Integer[count];
        for (int i = 0; i < count; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Float.compare(vars[a], vars[b]));
        int keep = Math.max(8, count * 30 / 100);

        float[] slopes = new float[keep * (keep - 1) / 2];
        int sCnt = 0;
        for (int i = 0; i < keep; i++) {
            int ia = order[i];
            for (int j = i + 1; j < keep; j++) {
                int ib = order[j];
                float dm = means[ib] - means[ia];
                if (Math.abs(dm) > 0.05f) {
                    slopes[sCnt++] = (vars[ib] - vars[ia]) / dm;
                }
            }
        }
        if (sCnt == 0) {
            return;
        }
        float aEst = Math.max(0.0f, medianSlice(slopes, sCnt));

        float[] intercepts = new float[keep];
        for (int i = 0; i < keep; i++) {
            int idx = order[i];
            intercepts[i] = vars[idx] - aEst * means[idx];
        }
        float bEst = Math.max(1e-7f, medianSlice(intercepts, keep));

        core.poissonA = aEst;
        core.gaussianB = bEst;
        int n = w * h;
        for (int i = 0; i < n; i++) {
            core.localSigmaN2[i] = Math.max(1e-7f, aEst * core.localMean[i] + bEst);
        }
    }

    private void computeStructuralConfidence(float[] proxyY, ImageAnalysisCore core) {
        int w = core.width, h = core.height;
        Arrays.fill(core.tensor.gradX, 0.0f);
        Arrays.fill(core.tensor.gradY, 0.0f);
        Arrays.fill(ws.jxx, 0.0f);
        Arrays.fill(ws.jxy, 0.0f);
        Arrays.fill(ws.jyy, 0.0f);

        for (int y = 1; y < h - 1; y++) {
            int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
            for (int x = 1; x < w - 1; x++) {
                float gx = 0.125f * ((proxyY[ru + x + 1] + 2.0f * proxyY[rc + x + 1] + proxyY[rd + x + 1]) -
                        (proxyY[ru + x - 1] + 2.0f * proxyY[rc + x - 1] + proxyY[rd + x - 1]));
                float gy = 0.125f * ((proxyY[rd + x - 1] + 2.0f * proxyY[rd + x] + proxyY[rd + x + 1]) -
                        (proxyY[ru + x - 1] + 2.0f * proxyY[ru + x] + proxyY[ru + x + 1]));
                int i = rc + x;
                core.tensor.gradX[i] = gx;
                core.tensor.gradY[i] = gy;
                ws.jxx[i] = gx * gx;
                ws.jxy[i] = gx * gy;
                ws.jyy[i] = gy * gy;
            }
        }

        boxSum2D(ws.jxx, ws.scratch, ws.sJxx, w, h, 2);
        boxSum2D(ws.jxy, ws.scratch, ws.sJxy, w, h, 2);
        boxSum2D(ws.jyy, ws.scratch, ws.sJyy, w, h, 2);

        final float inv25 = 1.0f / 25.0f;
        for (int y = 0; y < h; y++) {
            int yu = clampi(y - 1, 0, h - 1) * w;
            int yd = clampi(y + 1, 0, h - 1) * w;
            int off = y * w;
            for (int x = 0; x < w; x++) {
                int i = off + x;
                float jxx = ws.sJxx[i] * inv25;
                float jxy = ws.sJxy[i] * inv25;
                float jyy = ws.sJyy[i] * inv25;

                float trace = jxx + jyy;
                float diff = jxx - jyy;
                float disc = (float) Math.sqrt(diff * diff + 4.0f * jxy * jxy);
                float lam1 = 0.5f * (trace + disc);
                float lam2 = Math.max(0.0f, 0.5f * (trace - disc));

                float coherence = (lam1 + lam2 > EPS) ? ((lam1 - lam2) / (lam1 + lam2 + EPS)) : 0.0f;
                float theta = (float) (0.5 * Math.atan2(2.0f * jxy, diff));

                core.tensor.coherence[i] = coherence;
                core.tensor.orientation[i] = theta;
                core.tensor.tangentX[i] = (float) -Math.sin(theta);
                core.tensor.tangentY[i] = (float) Math.cos(theta);

                float sigN2 = core.localSigmaN2[i];
                float sigmaN = (float) Math.sqrt(sigN2 + EPS);

                float gx = core.tensor.gradX[i], gy = core.tensor.gradY[i];
                float gmag = (float) Math.sqrt(gx * gx + gy * gy);
                float snrEdge = gmag / (2.5f * sigmaN + 1e-4f);
                core.confidence.edge[i] = clampf((snrEdge - 0.5f) * (0.4f + 0.6f * coherence), 0.0f, 1.0f);

                int xl = clampi(x - 1, 0, w - 1);
                int xr = clampi(x + 1, 0, w - 1);
                float cVal = proxyY[i];
                float dxx = proxyY[off + xl] + proxyY[off + xr] - 2.0f * cVal;
                float dyy = proxyY[yu + x] + proxyY[yd + x] - 2.0f * cVal;
                float ridgeResp = Math.max(Math.abs(dxx), Math.abs(dyy));
                core.confidence.ridge[i] = clampf((ridgeResp / (3.0f * sigmaN + 1e-4f) - 0.6f) * coherence, 0.0f, 1.0f);

                float lv = core.localVar[i];
                float varRatio = lv / (sigN2 + EPS);
                core.confidence.texture[i] = clampf((varRatio - 2.0f) * 0.25f * (1.0f - coherence), 0.0f, 1.0f);
                core.confidence.noise[i] = clampf(sigN2 / (lv + sigN2 + EPS) * 1.4f, 0.0f, 1.0f);
            }
        }
    }

    // ========================================================================
    // 7. Filtering Engines (Switching Median, Directional Wiener, Fusion)
    // ========================================================================

    private static void detectAndFilterImpulse(float[] src, float[] out, ImageAnalysisCore core) {
        int w = core.width, h = core.height;
        float[] win3 = new float[9];
        float[] absDev3 = new float[9];
        float[] win5 = new float[25];

        for (int y = 0; y < h; y++) {
            int off = y * w;
            for (int x = 0; x < w; x++) {
                int i = off + x;
                float val = src[i];

                int idx = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    int row = clampi(y + dy, 0, h - 1) * w;
                    for (int dx = -1; dx <= 1; dx++) {
                        win3[idx++] = src[row + clampi(x + dx, 0, w - 1)];
                    }
                }
                float med3 = median9(win3);
                for (int k = 0; k < 9; k++) {
                    absDev3[k] = Math.abs(win3[k] - med3);
                }
                float mad3 = median9(absDev3);
                float zM = Math.abs(val - med3) / (1.4826f * mad3 + 1e-4f);

                float thresh = 3.5f * (1.0f + 1.5f * core.confidence.ridge[i]);
                if (zM > thresh) {
                    core.confidence.impulseMask[i] = clampf((zM - thresh) / 3.0f, 0.0f, 1.0f);
                    if (med3 <= 0.01f || med3 >= 0.99f) {
                        int idx5 = 0;
                        for (int dy = -2; dy <= 2; dy++) {
                            int row = clampi(y + dy, 0, h - 1) * w;
                            for (int dx = -2; dx <= 2; dx++) {
                                win5[idx5++] = src[row + clampi(x + dx, 0, w - 1)];
                            }
                        }
                        Arrays.sort(win5);
                        out[i] = win5[12];
                    } else {
                        out[i] = med3;
                    }
                } else {
                    core.confidence.impulseMask[i] = 0.0f;
                    out[i] = val;
                }
            }
        }
    }

    private static void applyDirectionalWiener(float[] src, ImageAnalysisCore core,
                                               float[] dst, float strengthScale) {
        int w = core.width, h = core.height;
        float[] cohP = core.tensor.coherence;
        float[] txP = core.tensor.tangentX;
        float[] tyP = core.tensor.tangentY;
        float[] sn2P = core.localSigmaN2;

        float sigPar = 1.6f * strengthScale;
        float inv2Par2 = 0.5f / (sigPar * sigPar);

        for (int y = 0; y < h; y++) {
            int off = y * w;
            for (int x = 0; x < w; x++) {
                int i = off + x;
                float tx = txP[i], ty = tyP[i];
                float sigPerp = Math.max(0.35f, 1.6f * (1.0f - 0.78f * cohP[i]) * strengthScale);
                float inv2Perp2 = 0.5f / (sigPerp * sigPerp);

                float wSum = 0.0f, meanAcc = 0.0f, sqAcc = 0.0f;
                for (int dy = -2; dy <= 2; dy++) {
                    int row = clampi(y + dy, 0, h - 1) * w;
                    for (int dx = -2; dx <= 2; dx++) {
                        float uPar = dx * tx + dy * ty;
                        float uPerp = -dx * ty + dy * tx;
                        float wt = (float) Math.exp(-(uPar * uPar * inv2Par2 + uPerp * uPerp * inv2Perp2));
                        float v = src[row + clampi(x + dx, 0, w - 1)];
                        wSum += wt;
                        meanAcc += wt * v;
                        sqAcc += wt * v * v;
                    }
                }

                float mu = meanAcc / (wSum + EPS);
                float localV = Math.max(0.0f, (sqAcc / (wSum + EPS)) - mu * mu);
                float sigN2 = sn2P[i] * strengthScale;
                float gain = Math.max(localV - sigN2, 0.0f) / (localV + EPS);
                dst[i] = mu + gain * (src[i] - mu);
            }
        }
    }

    private void applyStructureGatedFusion(float[] orig, float[] filtered, ImageAnalysisCore core,
                                           float[] lambdaMap, float[] denoisedOut, float strengthScale) {
        int n = orig.length;
        float we = config.structure.weightEdge;
        float wt = config.structure.weightTexture;
        float wr = config.structure.weightRidge;

        for (int i = 0; i < n; i++) {
            float p = clampf(Math.max(we * core.confidence.edge[i],
                    Math.max(wt * core.confidence.texture[i], wr * core.confidence.ridge[i])), 0.0f, 1.0f);
            float lam = clampf(core.confidence.noise[i] * (1.0f - p) * strengthScale, 0.0f, 1.0f);
            lambdaMap[i] = lam;
            denoisedOut[i] = orig[i] + lam * (filtered[i] - orig[i]);
        }
    }

    // ========================================================================
    // 8. O(1) Residual Noise Verification & Local Rollback
    // ========================================================================

    private float verifyAndRollback(float[] orig, float[] denoised, ImageAnalysisCore core,
                                    float[] lambdaMap, float[] betaMap, float[] outFinal) {
        int w = core.width, h = core.height, n = w * h;
        RollbackConfig p = config.rollback;
        int nArea = (2 * p.windowRadius + 1) * (2 * p.windowRadius + 1);
        float invN = 1.0f / nArea;
        float invTg = 1.0f / Math.max(1e-4f, 1.0f - p.tauGrad);
        float invTa = 1.0f / Math.max(1e-4f, 1.0f - p.tauAuto);

        for (int i = 0; i < n; i++) {
            ws.rBuf[i] = orig[i] - denoised[i];
        }
        boxSum2D(ws.rBuf, ws.scratch, ws.sumR, w, h, p.windowRadius);
        for (int i = 0; i < n; i++) {
            ws.rTilde[i] = ws.rBuf[i] - ws.sumR[i] * invN;
        }

        Arrays.fill(ws.dotRD, 0.0f);
        Arrays.fill(ws.nrmR2, 0.0f);
        Arrays.fill(ws.nrmD2, 0.0f);
        for (int y = 1; y < h - 1; y++) {
            int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
            for (int x = 1; x < w - 1; x++) {
                int idx = rc + x;
                float gxR = ws.rBuf[idx + 1] - ws.rBuf[idx - 1];
                float gyR = ws.rBuf[rd + x] - ws.rBuf[ru + x];
                float gxD = denoised[idx + 1] - denoised[idx - 1];
                float gyD = denoised[rd + x] - denoised[ru + x];

                ws.dotRD[idx] = gxR * gxD + gyR * gyD;
                ws.nrmR2[idx] = gxR * gxR + gyR * gyR;
                ws.nrmD2[idx] = gxD * gxD + gyD * gyD;
            }
        }
        boxSum2D(ws.dotRD, ws.scratch, ws.sumDot, w, h, p.windowRadius);
        boxSum2D(ws.nrmR2, ws.scratch, ws.sumNR2, w, h, p.windowRadius);
        boxSum2D(ws.nrmD2, ws.scratch, ws.sumND2, w, h, p.windowRadius);

        for (int i = 0; i < n; i++) {
            ws.r2[i] = ws.rTilde[i] * ws.rTilde[i];
        }
        boxSum2D(ws.r2, ws.scratch, ws.sumR2, w, h, p.windowRadius);

        Arrays.fill(ws.maxAbsCov, 0.0f);
        int[][] shifts = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
        for (int[] s : shifts) {
            int dx = s[0], dy = s[1];
            int yStart = Math.max(0, -dy), yEnd = Math.min(h - 1, h - 1 - dy);
            int xStart = Math.max(0, -dx), xEnd = Math.min(w - 1, w - 1 - dx);

            Arrays.fill(ws.prodShift, 0.0f);
            for (int y = yStart; y <= yEnd; y++) {
                int ra = y * w;
                int rb = (y + dy) * w + dx;
                for (int x = xStart; x <= xEnd; x++) {
                    ws.prodShift[ra + x] = ws.rTilde[ra + x] * ws.rTilde[rb + x];
                }
            }
            boxSum2D(ws.prodShift, ws.scratch, ws.sumCov, w, h, p.windowRadius);
            for (int i = 0; i < n; i++) {
                ws.maxAbsCov[i] = Math.max(ws.maxAbsCov[i], Math.abs(ws.sumCov[i]));
            }
        }

        int rollbackPixels = 0;
        float rho0 = core.baselineAutocorrRho0;
        boolean fastP15 = Math.abs(p.sharpnessExpP - 1.5f) < 1e-3f;

        for (int i = 0; i < n; i++) {
            float sigN2 = core.localSigmaN2[i];
            float epsG = p.cGrad * nArea * sigN2 + EPS;
            float epsA = p.cAuto * nArea * sigN2 + EPS;

            float denomG = (float) Math.sqrt((ws.sumNR2[i] + epsG) * (ws.sumND2[i] + epsG));
            float sGrad = Math.max(0.0f, ws.sumDot[i]) / denomG;
            float sAutoAdj = Math.max(0.0f, (ws.maxAbsCov[i] / (ws.sumR2[i] + epsA)) - rho0);

            float lG = clampf((sGrad - p.tauGrad) * invTg, 0.0f, 1.0f);
            float lA = clampf((sAutoAdj - p.tauAuto) * invTa, 0.0f, 1.0f);
            float l = Math.max(lG, lA);
            if (l > 0.0f) {
                rollbackPixels++;
            }

            float lPow = fastP15 ? (l * (float) Math.sqrt(l)) : (float) Math.pow(l, p.sharpnessExpP);
            float beta = p.maxRollbackGamma * lPow * (1.0f - core.confidence.impulseMask[i]);

            betaMap[i] = beta;
            lambdaMap[i] *= (1.0f - beta);
            outFinal[i] = clampf(denoised[i] + beta * ws.rBuf[i], 0.0f, 1.0f);
        }

        return (float) rollbackPixels / n;
    }

    // ========================================================================
    // 9. Optional Enhancements & O(1) Separable Box Sum
    // ========================================================================

    private void applyNoiseAwareClahe(float[] yPlane, ImageAnalysisCore core) {
        int w = core.width, h = core.height;
        int tileW = Math.max(32, w / 8), tileH = Math.max(32, h / 8);
        float[] hist = new float[256];
        float[] cdf = new float[256];

        for (int ty = 0; ty < h; ty += tileH) {
            int yEnd = Math.min(h, ty + tileH);
            for (int tx = 0; tx < w; tx += tileW) {
                int xEnd = Math.min(w, tx + tileW);
                Arrays.fill(hist, 0.0f);

                float avgNoise = 0.0f;
                int count = 0;
                for (int y = ty; y < yEnd; y++) {
                    int off = y * w;
                    for (int x = tx; x < xEnd; x++) {
                        int b = clampi((int) (yPlane[off + x] * 255.0f + 0.5f), 0, 255);
                        hist[b] += 1.0f;
                        avgNoise += core.confidence.noise[off + x];
                        count++;
                    }
                }
                if (count == 0) {
                    continue;
                }
                avgNoise /= count;

                float cLimit = 1.0f + (config.enhancement.claheMaxClipLimit - 1.0f) /
                        (1.0f + config.enhancement.claheNoiseSensitivityK * avgNoise);
                float clipVal = cLimit * (count / 256.0f);

                float excess = 0.0f;
                for (int b = 0; b < 256; b++) {
                    if (hist[b] > clipVal) {
                        excess += hist[b] - clipVal;
                        hist[b] = clipVal;
                    }
                }
                float redist = excess / 256.0f;
                float runSum = 0.0f;
                for (int b = 0; b < 256; b++) {
                    runSum += hist[b] + redist;
                    cdf[b] = runSum / count;
                }

                for (int y = ty; y < yEnd; y++) {
                    int off = y * w;
                    for (int x = tx; x < xEnd; x++) {
                        float v = yPlane[off + x];
                        if (v <= 0.01f || v >= 0.99f) {
                            continue;
                        }
                        int b = clampi((int) (v * 255.0f + 0.5f), 0, 255);
                        yPlane[off + x] = clampf(cdf[b], 0.0f, 1.0f);
                    }
                }
            }
        }
    }

    private void applyAdaptiveSharpening(float[] yPlane, ImageAnalysisCore core) {
        int w = core.width, h = core.height, n = w * h;
        boxSum2D(yPlane, ws.scratch, ws.sumR, w, h, 1);
        System.arraycopy(yPlane, 0, ws.denoisedTmp, 0, n);

        final float inv9 = 1.0f / 9.0f;
        float kMax = config.enhancement.sharpeningMaxGain;
        float we = config.structure.weightEdge;
        float wt = config.structure.weightTexture;
        float wr = config.structure.weightRidge;

        for (int y = 0; y < h; y++) {
            int off = y * w;
            for (int x = 0; x < w; x++) {
                int i = off + x;
                float p = clampf(Math.max(we * core.confidence.edge[i],
                        Math.max(wt * core.confidence.texture[i], wr * core.confidence.ridge[i])), 0.0f, 1.0f);
                float kXy = kMax * p * (1.0f - core.confidence.noise[i]);
                float sh = ws.denoisedTmp[i] + kXy * (ws.denoisedTmp[i] - ws.sumR[i] * inv9);

                if (config.enhancement.clampLocalExtrema) {
                    float lo = 1.0f, hi = 0.0f;
                    for (int dy = -1; dy <= 1; dy++) {
                        int row = clampi(y + dy, 0, h - 1) * w;
                        for (int dx = -1; dx <= 1; dx++) {
                            float v = ws.denoisedTmp[row + clampi(x + dx, 0, w - 1)];
                            if (v < lo) lo = v;
                            if (v > hi) hi = v;
                        }
                    }
                    sh = clampf(sh, lo, hi);
                }
                yPlane[i] = clampf(sh, 0.0f, 1.0f);
            }
        }
    }

    private void boxSum2D(float[] src, float[] tmp, float[] dst, int w, int h, int radius) {
        for (int y = 0; y < h; y++) {
            int row = y * w;
            double acc = 0.0;
            for (int k = -radius; k <= radius; k++) {
                acc += src[row + clampi(k, 0, w - 1)];
            }
            tmp[row] = (float) acc;
            for (int x = 1; x < w; x++) {
                int addIdx = Math.min(x + radius, w - 1);
                int subIdx = Math.max(x - radius - 1, 0);
                acc += src[row + addIdx] - src[row + subIdx];
                tmp[row + x] = (float) acc;
            }
        }

        float[] accRow = ws.accRow;
        Arrays.fill(accRow, 0.0f);
        for (int k = -radius; k <= radius; k++) {
            int inRow = clampi(k, 0, h - 1) * w;
            for (int x = 0; x < w; x++) {
                accRow[x] += tmp[inRow + x];
            }
        }
        System.arraycopy(accRow, 0, dst, 0, w);

        for (int y = 1; y < h; y++) {
            int addRow = Math.min(y + radius, h - 1) * w;
            int subRow = Math.max(y - radius - 1, 0) * w;
            int outRow = y * w;
            for (int x = 0; x < w; x++) {
                accRow[x] += tmp[addRow + x] - tmp[subRow + x];
                dst[outRow + x] = accRow[x];
            }
        }
    }

    // ========================================================================
    // 10. Utility Helpers
    // ========================================================================

    private static float clampf(float v, float lo, float hi) {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    private static int clampi(int v, int lo, int hi) {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    private static float medianSlice(float[] arr, int len) {
        if (len <= 0) {
            return 0.0f;
        }
        Arrays.sort(arr, 0, len);
        return arr[len / 2];
    }

    private static float median9(float[] a) {
        Arrays.sort(a);
        return a[4];
    }
}