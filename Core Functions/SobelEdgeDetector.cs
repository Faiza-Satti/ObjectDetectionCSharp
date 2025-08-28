using System.Drawing;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Emgu.CV.Util;

namespace Geeks_Tech_Assessment.Core_Functions
{
    public class SobelEdgeDetector
    {
        public static Mat ProcessImageBySobel(Mat source)
        {
            Mat outputImage = new Mat();

            CvInvoke.Threshold(source, outputImage, 0, 255, ThresholdType.Otsu | ThresholdType.Binary);
            Mat sobelX = new Mat();
            Mat sobelY = new Mat();
            Mat absSobelX = new Mat();
            Mat absSobelY = new Mat();
            Mat sobelEdges = new Mat();
            CvInvoke.Sobel(outputImage, sobelX, DepthType.Cv16S, 1, 0, 3);
            CvInvoke.Sobel(outputImage, sobelY, DepthType.Cv16S, 0, 1, 3);
            CvInvoke.AbsDiff(sobelX, new Mat(sobelX.Size, sobelX.Depth, sobelX.NumberOfChannels), absSobelX);
            CvInvoke.AbsDiff(sobelY, new Mat(sobelY.Size, sobelY.Depth, sobelY.NumberOfChannels), absSobelY);
            CvInvoke.AddWeighted(sobelX, 0.5, sobelY, 0.5, 0, sobelEdges);
            CvInvoke.AddWeighted(absSobelX, 0.5, absSobelY, 0.5, 0, sobelEdges);

            sobelEdges.ConvertTo(sobelEdges, DepthType.Cv8U);
            Mat kernel = CvInvoke.GetStructuringElement(ElementShape.Rectangle, new Size(3, 3), new Point(-1, -1));
            CvInvoke.MorphologyEx(sobelEdges, sobelEdges, MorphOp.Close, kernel, new Point(-1, -1), 2, BorderType.Default, new MCvScalar(0));
            
            VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
            Mat hierarchy = new Mat();

            CvInvoke.FindContours(sobelEdges, contours, hierarchy, RetrType.External, ChainApproxMethod.ChainApproxSimple);
            outputImage = new Mat(sobelEdges.Size, DepthType.Cv8U, 3);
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
