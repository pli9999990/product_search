package com.xm.search.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * A single product result returned from the vector search.
 * Fields map directly to the amazon-products.csv columns stored in Qdrant.
 * Results are sorted descending by relevanceScore (cosine similarity).
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class SearchResult {

    private String asin;
    private String title;
    private String brand;
    private String description;
    private String features;
    private String categories;
    private String rootCategory;
    private double rating;
    private int reviewsCount;
    private String finalPrice;
    private String availability;
    private String imageUrl;
    private String department;
    /** Cosine similarity score in [0, 1]; higher = more relevant */
    private double relevanceScore;
}
