import zermind.apn.AdaptivePhotometricNormalization;
import java.awt.image.BufferedImage;
import java.nio.*;
import java.nio.file.*;
import java.io.*;
import java.util.Locale;
public class ApnRunner {
    static void floats(Path path,float[] values) throws IOException {
        ByteBuffer buf=ByteBuffer.allocate(4*values.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(values); Files.write(path,buf.array());
    }
    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT); int w=Integer.parseInt(args[2]),h=Integer.parseInt(args[3]),c=Integer.parseInt(args[4]),warm=Integer.parseInt(args[5]),runs=Integer.parseInt(args[6]);
        byte[] input=Files.readAllBytes(Path.of(args[0])); if(input.length!=w*h*c)throw new IOException("Invalid input length");
        BufferedImage img=new BufferedImage(w,h,c==4?BufferedImage.TYPE_INT_ARGB:BufferedImage.TYPE_INT_RGB); int[] pix=new int[w*h];
        for(int i=0;i<pix.length;i++){int j=i*c;pix[i]=((c==4?input[j+3]&255:255)<<24)|((input[j]&255)<<16)|((input[j+1]&255)<<8)|(input[j+2]&255);}
        img.setRGB(0,0,w,h,pix,0,w); Path out=Path.of(args[1]);Files.createDirectories(out);
        var engine=new AdaptivePhotometricNormalization(); AdaptivePhotometricNormalization.ApnResult r=null;
        try(PrintWriter t=new PrintWriter(Files.newBufferedWriter(out.resolve("timings.txt")))){
            for(int i=-warm;i<runs;i++){r=null;long a=System.nanoTime();r=engine.normalizeWithDiagnostics(img);long b=System.nanoTime();if(i>=0)t.println((b-a)/1e6);}
        }
        r.normalizedImage.getRGB(0,0,w,h,pix,0,w);byte[] result=new byte[input.length];for(int i=0;i<pix.length;i++){int j=i*c;result[j]=(byte)(pix[i]>>>16);result[j+1]=(byte)(pix[i]>>>8);result[j+2]=(byte)pix[i];if(c==4)result[j+3]=(byte)(pix[i]>>>24);}Files.write(out.resolve("image.bin"),result);
        floats(out.resolve("illumination_map.bin"),r.illuminationMap);floats(out.resolve("transmission_map.bin"),r.transmissionMap);floats(out.resolve("gain_map.bin"),r.gainMap);floats(out.resolve("rollback_alpha_map.bin"),r.rollbackAlphaMap);Files.write(out.resolve("status_bitmask.bin"),r.statusBitmask);Files.write(out.resolve("validity_class.bin"),r.validityClass);
        try(PrintWriter d=new PrintWriter(Files.newBufferedWriter(out.resolve("diagnostics.txt")))){d.println(r.estimatedSigma);for(float x:r.estimatedIlluminant)d.println(x);for(float x:r.estimatedAirlight)d.println(x);d.println(r.appliedPolarizerStrength);}
    }
}
