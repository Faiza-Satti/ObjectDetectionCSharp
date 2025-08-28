using Emgu.CV;
using Emgu.CV.CvEnum;
using Geeks_Tech_Assessment.Core_Functions;

string projectRoot = Directory.GetParent(AppDomain.CurrentDomain.BaseDirectory).Parent.Parent.Parent.FullName;
string inputFolder = Path.Combine(projectRoot, "Assets", "Input");
string outputFolder = Path.Combine(projectRoot, "Assets", "Output");

int fileCounter = 1;
string[] inputFiles = Directory.GetFiles(inputFolder, "*.*", SearchOption.TopDirectoryOnly);
foreach (string inputFile in inputFiles)
{
    Mat source = CvInvoke.Imread(inputFile, ImreadModes.Grayscale);
    Mat output;

    output = CannyEdgeDetector.ProcessImageByCanny(source); // Canny Algorithm
    //output = SobelEdgeDetector.ProcessImageBySobel(source); // Sobel Algorithm

    string outputFilePath = Path.Combine(outputFolder, $"Output {fileCounter}.jpg");
    CvInvoke.Imwrite(outputFilePath, output);
    CvInvoke.Imshow($"Edge Detection - Output {fileCounter}", output);
    CvInvoke.WaitKey(3000);
    fileCounter++;
}