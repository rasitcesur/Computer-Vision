
import java.io.*;
import java.nio.file.*;
import java.util.*;

public final class AnrJavaRunner {
    private static final class ImageData {
        int width, height, channels;
        byte[] data;
    }

    private static int nextToken(InputStream in) throws IOException {
        int c;
        do {
            c = in.read();
            if (c == '#') {
                while (c != '\n' && c != -1) c = in.read();
            }
        } while (Character.isWhitespace(c));
        return c;
    }

    private static String readToken(InputStream in) throws IOException {
        StringBuilder sb = new StringBuilder();
        int c = nextToken(in);
        while (c != -1 && !Character.isWhitespace(c)) {
            sb.append((char)c);
            c = in.read();
        }
        return sb.toString();
    }

    private static ImageData readPnm(Path path) throws IOException {
        try (InputStream in = Files.newInputStream(path)) {
            String magic = readToken(in);
            int channels = magic.equals("P6") ? 3 : 1;
            int width = Integer.parseInt(readToken(in));
            int height = Integer.parseInt(readToken(in));
            int maxVal = Integer.parseInt(readToken(in));
            if (maxVal != 255) throw new IOException("Only 8-bit PPM/PGM is supported.");
            byte[] raw = in.readAllBytes();
            int expected = width * height * channels;
            if (raw.length < expected) throw new IOException("Truncated PNM file.");
            ImageData img = new ImageData();
            img.width = width; img.height = height; img.channels = channels;
            img.data = Arrays.copyOf(raw, expected);
            return img;
        }
    }

    private static void writePnm(Path path, AdaptiveNoiseRemoval.PlanarImage img) throws IOException {
        try (OutputStream out = Files.newOutputStream(path)) {
            int w = img.width, h = img.height, c = img.channels;
            out.write((c == 1 ? "P5\n" : "P6\n").getBytes());
            out.write((w + " " + h + "\n255\n").getBytes());
            byte[] raw = new byte[w*h*c];
            if (c == 1) {
                for (int i = 0; i < w*h; i++) raw[i] = (byte)Math.max(0, Math.min(255, Math.round(img.planes[0][i] * 255f)));
            } else {
                for (int i = 0; i < w*h; i++) {
                    raw[3*i]   = (byte)Math.max(0, Math.min(255, Math.round(img.planes[0][i] * 255f)));
                    raw[3*i+1] = (byte)Math.max(0, Math.min(255, Math.round(img.planes[1][i] * 255f)));
                    raw[3*i+2] = (byte)Math.max(0, Math.min(255, Math.round(img.planes[2][i] * 255f)));
                }
            }
            out.write(raw);
        }
    }

    private static String toJson(AdaptiveNoiseRemoval.Diagnostics d, double medianMs, int warmup, int runs) {
        return String.format(Locale.US,
            "{\n  \"engine\": \"java\",\n  \"median_elapsed_ms\": %.6f,\n  \"warmup\": %d,\n  \"runs\": %d,\n  \"diagnostics\": {\n    \"estimated_global_sigma\": %.8f,\n    \"poisson_a\": %.8f,\n    \"gaussian_b\": %.8f,\n    \"baseline_autocorr_rho0\": %.8f,\n    \"impulse_pixel_ratio\": %.8f,\n    \"rollback_pixel_ratio\": %.8f,\n    \"iterations_executed\": %d,\n    \"elapsed_ms_last\": %.6f\n  }\n}\n",
            medianMs, warmup, runs,
            d.estimatedGlobalSigma, d.poissonA, d.gaussianB, d.baselineAutocorrRho0,
            d.impulsePixelRatio, d.rollbackPixelRatio, d.iterationsExecuted, d.elapsedMs);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: AnrJavaRunner <input.pnm> <output.pnm> <metrics.json> [runs] [warmup]");
            System.exit(2);
        }
        Path inputPath = Paths.get(args[0]);
        Path outputPath = Paths.get(args[1]);
        Path jsonPath = Paths.get(args[2]);
        int runs = args.length > 3 ? Integer.parseInt(args[3]) : 5;
        int warmup = args.length > 4 ? Integer.parseInt(args[4]) : 1;

        ImageData input = readPnm(inputPath);
        AdaptiveNoiseRemoval engine = new AdaptiveNoiseRemoval();
        ArrayList<Double> elapsed = new ArrayList<>();
        AdaptiveNoiseRemoval.Result last = null;
        for (int i = 0; i < warmup + runs; i++) {
            last = engine.process(input.data, input.width, input.height, input.channels, input.width * input.channels);
            if (i >= warmup) elapsed.add(last.diagnostics.elapsedMs);
        }
        Collections.sort(elapsed);
        double median = elapsed.get(elapsed.size() / 2);
        writePnm(outputPath, last.denoised);
        Files.writeString(jsonPath, toJson(last.diagnostics, median, warmup, runs));
    }
}
