using System.Drawing;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Emgu.CV.Util;

namespace Geeks_Tech_Assessment.Core_Functions
{
    public class CannyEdgeDetector
    {
        public static Mat ProcessImageByCanny(Mat source)
        {
            Mat outputImage = new Mat();

            CvInvoke.Threshold(source, outputImage, 0, 255, ThresholdType.Otsu | ThresholdType.Binary);
            CvInvoke.Canny(outputImage, outputImage, 100, 250);
            Mat kernel = CvInvoke.GetStructuringElement(ElementShape.Rectangle, new Size(3, 3), new Point(-1, -1));
            CvInvoke.MorphologyEx(outputImage, outputImage, MorphOp.Close, kernel, new Point(-1, -1), 2, BorderType.Default, new MCvScalar(0));
            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hierarchy = new Mat();
            CvInvoke.FindContours(outputImage, contours, hierarchy, RetrType.External, ChainApproxMethod.ChainApproxSimple);
            outputImage = new Mat(outputImage.Size, DepthType.Cv8U, 3);
            outputImage.SetTo(new MCvScalar(255, 255, 255));
            for (int i = 0; i < contours.Size; i++)
            {
                double area = CvInvoke.ContourArea(contours[i]);
                if (area > 500)
                {
                    CvInvoke.DrawContours(outputImage, contours, i, new MCvScalar(255, 0, 0), 2);
                }
            }

            int newWidth = 800;
            int newHeight = (int)((double)outputImage.Height / outputImage.Width * newWidth);
            Mat resizedImage = new Mat();
            CvInvoke.Resize(outputImage, resizedImage, new Size(newWidth, newHeight), 0, 0, Inter.Linear);
            return resizedImage;
        }
    }
}
