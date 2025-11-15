package com.example;

import org.apache.mahout.cf.taste.eval.IRStatistics;
import org.apache.mahout.cf.taste.impl.common.LongPrimitiveIterator;
import org.apache.mahout.cf.taste.impl.model.file.FileDataModel;
import org.apache.mahout.cf.taste.model.DataModel;
import org.apache.mahout.cf.taste.impl.similarity.PearsonCorrelationSimilarity;
import org.apache.mahout.cf.taste.impl.neighborhood.NearestNUserNeighborhood;
import org.apache.mahout.cf.taste.impl.recommender.GenericUserBasedRecommender;
import org.apache.mahout.cf.taste.impl.recommender.GenericItemBasedRecommender;
import org.apache.mahout.cf.taste.similarity.UserSimilarity;
import org.apache.mahout.cf.taste.neighborhood.UserNeighborhood;
import org.apache.mahout.cf.taste.recommender.RecommendedItem;
import org.apache.mahout.cf.taste.similarity.ItemSimilarity;
import org.apache.mahout.cf.taste.impl.similarity.LogLikelihoodSimilarity;
import org.apache.mahout.cf.taste.recommender.Recommender;

import java.io.File;
import java.util.List;

public class RecommenderExample {

    public static void main(String[] args) throws Exception {
        File dataFile = new File("data/dataset.csv");
        DataModel model = new FileDataModel(dataFile);

        System.out.println("--- User-based recommender ---");
        userBased(model, 1L, 5);

        System.out.println("\n--- Item-based recommender ---");
        itemBased(model, 1L, 5);

        System.out.println("\n--- Sample recommendations for all users (user-based) ---");
        userBasedAll(model, 5);
    }

    private static void userBased(DataModel model, long userID, int howMany) throws Exception {
        UserSimilarity similarity = new PearsonCorrelationSimilarity(model);
        UserNeighborhood neighborhood = new NearestNUserNeighborhood(2, similarity, model);
        Recommender recommender = new GenericUserBasedRecommender(model, neighborhood, similarity);

        List<RecommendedItem> recommendations = recommender.recommend(userID, howMany);
        if (recommendations.isEmpty()) {
            System.out.println("No recommendations for user " + userID);
        } else {
            for (RecommendedItem r : recommendations) {
                System.out.printf("User %d => Recommend item %d (value: %.4f)\n", userID, r.getItemID(), r.getValue());
            }
        }
    }

    private static void itemBased(DataModel model, long userID, int howMany) throws Exception {
        ItemSimilarity itemSimilarity = new LogLikelihoodSimilarity(model);
        Recommender recommender = new GenericItemBasedRecommender(model, itemSimilarity);

        List<RecommendedItem> recommendations = recommender.recommend(userID, howMany);
        if (recommendations.isEmpty()) {
            System.out.println("No item-based recommendations for user " + userID);
        } else {
            for (RecommendedItem r : recommendations) {
                System.out.printf("User %d => Recommend item %d (value: %.4f)\n", userID, r.getItemID(), r.getValue());
            }
        }
    }

    private static void userBasedAll(DataModel model, int howMany) throws Exception {
        UserSimilarity similarity = new PearsonCorrelationSimilarity(model);
        UserNeighborhood neighborhood = new NearestNUserNeighborhood(2, similarity, model);
        Recommender recommender = new GenericUserBasedRecommender(model, neighborhood, similarity);

        LongPrimitiveIterator it = model.getUserIDs();
        while (it.hasNext()) {
            long uid = it.nextLong();
            List<RecommendedItem> recs = recommender.recommend(uid, howMany);
            System.out.print("User " + uid + ": ");
            if (recs.isEmpty()) {
                System.out.println("(no recommendations)");
            } else {
                for (RecommendedItem r : recs) {
                    System.out.print("[item:" + r.getItemID() + ", score:" + String.format("%.3f", r.getValue()) + "] ");
                }
                System.out.println();
            }
        }
    }
}
