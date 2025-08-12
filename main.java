
import java.util.*;

public class LoanDefaultPredictor {

    // Training data format: [Income, Age, LoanAmount, CreditHistory, Default]
    private static String[][] trainingData = {
        {"high", "senior", "low", "good", "no"},
        {"medium", "middle", "high", "bad", "yes"},
        {"low", "young", "high", "bad", "yes"},
        {"high", "middle", "low", "good", "no"},
        {"low", "senior", "high", "bad", "yes"},
        {"medium", "young", "low", "good", "no"},
        {"medium", "young", "high", "bad", "yes"},
        {"high", "middle", "high", "good", "no"},
    };

 
    private static Map<String, Map<String, Integer>> featureCounts = new HashMap<>();
    private static Map<String, Integer> classCounts = new HashMap<>();
    private static int totalSamples;

    public static void trainModel() {
        totalSamples = trainingData.length;

        for (String[] sample : trainingData) {
            String label = sample[4]; // yes or no
            classCounts.put(label, classCounts.getOrDefault(label, 0) + 1);

            for (int i = 0; i < 4; i++) {
                String key = "X" + i + "=" + sample[i] + "|Y=" + label;
                featureCounts.putIfAbsent(key, new HashMap<>());
                Map<String, Integer> map = featureCounts.get(key);
                map.put(label, map.getOrDefault(label, 0) + 1);
            }
        }
    }

    public static String predict(String income, String age, String loanAmount, String creditHistory) {
        String[] classes = {"yes", "no"};
        double maxProb = -1.0;
        String bestClass = "";

        for (String label : classes) {
            double prob = (double) classCounts.get(label) / totalSamples;

            String[] features = {income, age, loanAmount, creditHistory};
            for (int i = 0; i < 4; i++) {
                String key = "X" + i + "=" + features[i] + "|Y=" + label;
                int count = featureCounts.getOrDefault(key, new HashMap<>()).getOrDefault(label, 0);
                int classCount = classCounts.get(label);
                double conditional = (count + 1.0) / (classCount + 2); // Laplace smoothing
                prob *= conditional;
            }

            if (prob > maxProb) {
                maxProb = prob;
                bestClass = label;
            }
        }

        return bestClass;
    }

    public static void main(String[] args) {
        trainModel();

       
        String income = "low";
        String age = "young";
        String loanAmount = "high";
        String creditHistory = "bad";

        String prediction = predict(income, age, loanAmount, creditHistory);
        System.out.println("Predicted Loan Default: " + prediction);
    }
}
