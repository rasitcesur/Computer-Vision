import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.nio.file.*;
import java.util.Arrays;
import java.util.Locale;

public class EdgeDetectionTest {
    static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
    static byte[] validate(AdaptiveEdgeDetection engine, BufferedImage out, int w, int h) {
        check(out.getWidth() == w && out.getHeight() == h, "incorrect dimensions");
        check(out.getColorModel().getPixelSize() == 1, "not a one-bit image");
        byte[] flat = Arrays.copyOf(engine.getFlatEdgeMap(), w*h);
        for (int y=0; y<h; y++) for (int x=0; x<w; x++) {
            int v=flat[y*w+x];
            check(v==0 || v==1, "not binary");
            check(out.getRaster().getSample(x,y,0)==v, "packed / flat mismatch");
            if(v==1) {
                check(Float.isFinite(engine.getSubPixelX(x,y)), "non-finite x");
                check(Float.isFinite(engine.getSubPixelY(x,y)), "non-finite y");
            }
        }
        return flat;
    }
    public static void main(String[] args) throws Exception {
        int w=Integer.parseInt(args[0]), h=Integer.parseInt(args[1]);
        byte[] rgb=Files.readAllBytes(Path.of(args[2]));
        check(rgb.length==w*h*3, "incorrect RGB length");
        BufferedImage img=new BufferedImage(w,h,BufferedImage.TYPE_INT_RGB);
        int[] px=((DataBufferInt)img.getRaster().getDataBuffer()).getData();
        for(int i=0;i<px.length;i++) px[i]=((rgb[3*i]&255)<<16)|((rgb[3*i+1]&255)<<8)|(rgb[3*i+2]&255);
        AdaptiveEdgeDetection engine=new AdaptiveEdgeDetection();
        if(args[4].startsWith("global")) engine.setSpatialAdaptation(false);
        if(args[4].endsWith("_ridge")) engine.setRidgeDetection(true);
        int warm=Integer.parseInt(args[5]), n=Integer.parseInt(args[6]);
        byte[] first=validate(engine,engine.applyCanny(img),w,h);
        for(int i=0;i<warm;i++) engine.applyCanny(img);
        double[] ms=new double[n];
        for(int i=0;i<n;i++) {
            long start=System.nanoTime();
            BufferedImage out=engine.applyCanny(img);
            ms[i]=(System.nanoTime()-start)/1e6;
            check(Arrays.equals(first,validate(engine,out,w,h)),"non-deterministic output");
        }
        Files.write(Path.of(args[3]),first);
        String samples = Arrays.toString(ms);
        Arrays.sort(ms);
        double median=(ms[(n-1)/2]+ms[n/2])/2;
        System.out.printf(Locale.ROOT,"{\"samples_ms\":%s,\"median_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"noise_std\":%.6f,\"effective_sigma\":%.6f,\"estimated_gradient_density\":%.6f,\"effective_high_percentile\":%.6f}%n",samples,median,ms[0],ms[n-1],engine.getLastNoiseStd(),engine.getLastEffectiveSigma(),engine.getLastEdgeDensity(),engine.getLastEffectiveHighPercentile());
    }
}
